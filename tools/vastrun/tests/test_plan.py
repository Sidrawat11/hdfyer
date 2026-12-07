"""Pure parts: caps, deadline, bad-host limits, what is left and what to fetch, the status log, the skip list."""
import json, os, tempfile, time, unittest
from pathlib import Path

from vastrun import plan, runner, skips


class Caps(unittest.TestCase):
    def test_spend_and_reserve(self):
        self.assertAlmostEqual(plan.spend(3.6, 1800), 1.8)
        self.assertFalse(plan.over_budget(8.0, 600, 10, 3, reserve_usd=1.9))
        self.assertTrue(plan.over_budget(8.0, 600, 10, 3, reserve_usd=2.0))
        self.assertFalse(plan.over_budget(1, 3 * 3600 - 301, 10, 3, reserve_s=300))
        self.assertTrue(plan.over_budget(1, 3 * 3600 - 300, 10, 3, reserve_s=300))

    def test_traffic_is_counted(self):
        live = runner.Live(10, 3, 5)
        live.new_host({"dph_total": 3.6, "inet_up_cost": 0.0156, "inet_down_cost": 0.013}, 1)
        live.sent, live.received = 1e9, 6.5e9
        self.assertAlmostEqual(live.spent_current(), 0.013 + 6.5 * 0.0156, "uploads at inet_down_cost, downloads at inet_up_cost")

    def test_budget(self):
        b = plan.Budget(10, 3, 2, t0=time.time())
        self.assertIsNone(b.why_not_rent(4.0, time.time()))
        b.record(1, 9.5)  # $0.35 left under the $0.15 margin: less than 12 min at $4/h
        self.assertIn("left is under", b.why_not_rent(4.0, time.time()))
        b.record(2, 0.0)
        self.assertEqual(b.why_not_rent(0.0, time.time()), "2 attempts used")
        self.assertEqual(plan.Budget(10, 3, 5, deadline=time.time() - 1).why_not_rent(4.0, time.time()), "past the deadline")
        self.assertEqual(plan.Budget(10, 3, 5).must_stop(9.9, time.time()), "budget")

    def test_deadline(self):
        now = time.mktime(time.localtime(time.mktime((2026, 10, 19, 20, 25, 0, 0, 0, -1))))
        self.assertEqual(plan.parse_deadline("23:30", now) - now, 3 * 3600 + 5 * 60, "later today")
        self.assertEqual(plan.parse_deadline("20:00", now) - now, 24 * 3600 - 25 * 60, "already past: tomorrow")
        self.assertIsNone(plan.parse_deadline(None, now))

    def test_upload_judged_on_first_window(self):
        self.assertIsNone(plan.upload_too_slow(5e6, 10, 50, window_s=30))
        self.assertTrue(plan.upload_too_slow(150e6, 30, 50, window_s=30))
        self.assertFalse(plan.upload_too_slow(300e6, 30, 50, window_s=30))

    def test_pick_offer(self):
        offers = [{"machine_id": 1, "geolocation": "New Mexico, US"}, {"machine_id": 2, "geolocation": "Spain"},
                  {"machine_id": 3, "geolocation": "Japan"}]
        self.assertEqual(plan.pick_offer(offers, {"2"}, ["new mexico"])["machine_id"], 3)
        self.assertIsNone(plan.pick_offer(offers, {"2", "3"}, ["Mexico"]))


class Outputs(unittest.TestCase):
    def test_pending_and_fetch(self):
        outs = ["a.png", "b.png", "c.png"]
        self.assertEqual(plan.pending(outs, {"a.png": 9, "b.png": 0}), ["b.png", "c.png"], "an empty file counts as missing")
        remote = {"a.png": 9, "b.png": 5, "c.png": 7}
        self.assertEqual(plan.to_download(remote, {"a.png": 9, "b.png": 2}), ["b.png", "c.png"], "missing or cut off half-way")
        self.assertEqual(plan.to_download(remote, dict(remote)), [])

    def test_wanted(self):
        self.assertTrue(plan.wanted("training/L1/p.png", ("*.png",)), "'*' crosses directories")
        for name in ("x/p.tmp.png", "x/p.png.part", "x/p.tmp", "x/.hidden.png", "status.json", "status.log"):
            self.assertFalse(plan.wanted(name, ("*",)), name)
        self.assertFalse(plan.wanted("a.txt", ("*.png",)))

    def test_local_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "exams" / "A").mkdir(parents=True)
            (out / "exams" / "A" / "000.png").write_bytes(b"12345")
            (out / "exams" / "A" / "001.png.tmp.png").write_bytes(b"12")
            (out / "exams" / "A" / "002.png.part").write_bytes(b"12")
            (out / "status.json").write_text("{}")
            self.assertEqual(runner.local_sizes(str(out), ("*.png",)), {"exams/A/000.png": 5})
            self.assertEqual(runner.local_sizes(str(out)), {"exams/A/000.png": 5})

    def test_disk(self):
        self.assertTrue(plan.disk_ok(1500, 1000)); self.assertFalse(plan.disk_ok(1499, 1000))
        self.assertEqual(plan.remote_disk_gb(1e9, 1e9), 40); self.assertEqual(plan.remote_disk_gb(2e9, 30e9), 67)

    def test_process_pattern(self):
        job = runner.Job()
        self.assertEqual(runner.process_pattern(job, "PYTHONUNBUFFERED=1 /usr/bin/python code/w.py --x 1 > log 2>&1"), "code/w.py")
        job.process = "mytool"
        self.assertEqual(runner.process_pattern(job, "mytool --go"), "mytool")
        with self.assertRaises(ValueError):
            runner.process_pattern(runner.Job(), "mytool --go")

    def test_formatting(self):
        self.assertEqual(plan.bar(1, 4, 8), "[##------]  25.0%")
        self.assertEqual(plan.fmt_s(3725), "1:02:05"); self.assertEqual(plan.fmt_s(65), "01:05"); self.assertEqual(plan.fmt_s(None), "--:--")
        self.assertEqual(plan.fmt_bytes(6.1e9), "6.1 GB")
        self.assertEqual(plan.eta_s(25, 100, 50), 150); self.assertIsNone(plan.eta_s(0, 100, 50))


class StatusLogTicks(unittest.TestCase):
    def test_one_line_per_interval_plus_events(self):
        clock = [1000.0]
        with tempfile.TemporaryDirectory() as tmp:
            log = plan.StatusLog(tmp, lambda: {"attempt": 1, "attempts": 5, "phase": "Working", "done": 3, "total": 9, "unit": "pages",
                                               "spent_usd": 1.5}, every=60, clock=lambda: clock[0], unit="pages")
            for t in (1000, 1030, 1060, 1061, 1125, 1179, 1185):
                clock[0] = t; log.tick()
            log.write()  # an event (phase change, drop) always writes
            lines = open(os.path.join(tmp, "status.log")).read().splitlines()
            self.assertEqual(len(lines), 4 + 1)
            self.assertIn("3/9 pages", lines[0])
            log.write(final="DONE 9/9 pages downloaded")
            self.assertEqual(json.load(open(os.path.join(tmp, "status.json")))["final"], "DONE 9/9 pages downloaded")


class SkipList(unittest.TestCase):
    def test_add_remove_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = os.path.join(tmp, "cfg", "skip_machines.json")
            self.assertEqual(skips.load(f), {})
            skips.add(11, "upload 3 Mbit/s", project="a", file=f, geolocation="Spain")
            e = skips.load(f)["11"]
            self.assertEqual((e["reason"], e["project"], e["geolocation"]), ("upload 3 Mbit/s", "a", "Spain"))
            self.assertRegex(e["date"], r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d$")
            old = os.path.join(tmp, ".skip_machines.json")
            json.dump({"11": {"reason": "older", "time": "2026-10-01 10:00:00"},
                       "12": {"reason": "still loading", "time": "2026-10-02 11:00:00", "gpu": "H200"}}, open(old, "w"))
            self.assertEqual(skips.import_file(old, project="b", file=f), ["12"], "an entry already listed is kept as it is")
            got = skips.load(f)
            self.assertEqual(got["11"]["reason"], "upload 3 Mbit/s")
            self.assertEqual(got["12"], {"reason": "still loading", "date": "2026-10-02 11:00:00", "gpu": "H200", "project": "b"})
            skips.remove(11, file=f)
            self.assertEqual(set(skips.load(f)), {"12"})
            self.assertEqual([n for n in os.listdir(os.path.dirname(f)) if n.endswith(".tmp")], [], "written atomically")

    def test_location(self):
        old = {k: os.environ.get(k) for k in ("VASTRUN_SKIP_FILE", "XDG_CONFIG_HOME")}
        try:
            os.environ.pop("VASTRUN_SKIP_FILE", None); os.environ.pop("XDG_CONFIG_HOME", None)
            self.assertEqual(skips.path(), os.path.expanduser("~/.config/vastrun/skip_machines.json"))
            os.environ["VASTRUN_SKIP_FILE"] = "/x/s.json"
            self.assertEqual(skips.path(), "/x/s.json")
        finally:
            for k, v in old.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


if __name__ == "__main__":
    unittest.main()
