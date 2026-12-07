"""The runner end to end against the stand-in vastai and ssh, with the dummy job (no network, no GPU, no money).

In every scenario the instance is destroyed exactly once per rent.
"""
import json, os, tempfile, time, unittest
from pathlib import Path

from vastrun import plan
from vastrun.testing import DummyJob, StandIn, offer


class StandInRuns(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.s = StandIn(self.tmp).__enter__()

    def tearDown(self):
        self.s.__exit__(None, None, None)
        self._tmp.cleanup()

    def job(self, name="job", **kw):
        return DummyJob(self.tmp / name, **kw)

    def assertDestroyedOnce(self, r):
        self.assertTrue(r["creates"], "nothing was rented")
        self.assertEqual(r["destroys"], len(r["creates"]), "every rented instance is destroyed exactly once")

    def test_full_run(self):
        r = self.s.run(self.job(), [offer(1, 11)], {11: "ok"})
        self.assertEqual(r["code"], 0, r["out"])
        self.assertEqual(r["creates"], ["1"]); self.assertDestroyedOnce(r)
        self.assertEqual(len(r["files"]), 8)
        self.assertEqual(self.s.installs, [("tqdm",)])
        self.assertTrue(r["status_json"]["final"].startswith("DONE 8/8 files downloaded"))
        self.assertEqual(r["status_json"]["files_downloaded"], 8)
        lines = r["status"].strip().splitlines()
        self.assertTrue(lines[-1].split(" | ")[1].startswith("DONE"))
        self.assertTrue(any("/8 files" in l for l in lines), "status.log shows the job's progress")
        self.assertFalse(list((self.tmp / "out").rglob("*.part")), "no partial files left")

    def test_resume(self):
        """Stopped half-way by the deadline; the next run sends only the rest and the job ends complete."""
        job = self.job(n=12, delay=0.25)
        orig = plan.parse_deadline
        plan.parse_deadline = lambda hhmm, now: now + 2.5
        try:
            first = self.s.run(job, [offer(1, 11)], {11: "ok"}, "--deadline", "23:59")
        finally:
            plan.parse_deadline = orig
        self.assertEqual(first["code"], 1)
        self.assertIn("deadline", first["status_json"]["final"])
        self.assertDestroyedOnce(first)
        had = len(first["files"])
        self.assertTrue(0 < had < 12, f"the first run stops part-way, with what it did downloaded ({had})")
        second = self.s.run(job, [offer(2, 12)], {12: "ok"})
        self.assertEqual(second["code"], 0, second["out"])
        self.assertDestroyedOnce(second)
        self.assertEqual(len(second["files"]), 12)
        sent = json.load(open(self.s.remote / "todo.json"))
        self.assertEqual(len(sent), 12 - had, "only the missing outputs go to the second host")
        self.assertIn(f"{had} already downloaded", second["out"])

    def test_spend_cap_across_hosts(self):
        """$3600/h = $1/s: hosts stuck loading cost ~1-2 s each; renting stops before the cap is passed."""
        r = self.s.run(self.job(), [offer(20 + k, 30 + k, dph=3600.0) for k in range(5)], {30 + k: "loading" for k in range(5)},
                       "--max-usd", "4")
        self.assertEqual(r["code"], 1)
        self.assertTrue(1 <= len(r["creates"]) < 5)
        self.assertDestroyedOnce(r)
        self.assertLessEqual(r["status_json"]["spent_usd"], 4 + 1.2)
        self.assertIn("FAILED", r["status_json"]["final"])

    def test_spend_cap_mid_job(self):
        """The cap is reached while working: the job stops, what is done is downloaded, the host destroyed."""
        r = self.s.run(self.job(n=20, delay=0.3), [offer(1, 11, dph=3600.0)], {11: "ok"}, "--max-usd", "5")
        self.assertEqual(r["code"], 1, r["out"])
        self.assertDestroyedOnce(r)
        self.assertIn("budget", r["status_json"]["final"])
        self.assertTrue(0 < len(r["files"]) < 20, len(r["files"]))
        self.assertLessEqual(r["status_json"]["spent_usd"], 5 + 1.2)

    def test_deadline_no_new_host(self):
        orig = plan.parse_deadline
        plan.parse_deadline = lambda hhmm, now: now + 0.8
        try:
            r = self.s.run(self.job(), [offer(60 + k, 70 + k) for k in range(3)], {70 + k: "loading" for k in range(3)},
                           "--deadline", "23:59")
        finally:
            plan.parse_deadline = orig
        self.assertEqual(len(r["creates"]), 1); self.assertDestroyedOnce(r)
        self.assertEqual(r["code"], 1)
        self.assertIn("deadline", r["status_json"]["final"])

    def test_ctrl_c_once(self):
        """First Ctrl+C while working: the job is stopped, the finished outputs downloaded, then the host destroyed."""
        r = self.s.run(self.job(n=20, delay=0.15), [offer(1, 11)], {11: "ok"},
                       interrupt=[lambda st: st.get("unit") == "files" and st.get("done", 0) >= 3])
        self.assertEqual(len(r["interrupts"]), 1)
        self.assertEqual(r["code"], 1)
        self.assertDestroyedOnce(r)
        self.assertIn("FAILED (Ctrl+C)", r["status_json"]["final"])
        self.assertTrue(3 <= len(r["files"]) < 20, len(r["files"]))
        self.assertIn("downloading the finished files", r["out"])

    def test_ctrl_c_twice(self):
        """Second Ctrl+C during the (slow) download: destroyed at once, without waiting for the download."""
        r = self.s.run(self.job(n=20, delay=0.1, size=20_000), [offer(1, 11)], {11: "slowdown"},
                       interrupt=[lambda st: st.get("unit") == "files" and st.get("done", 0) >= 6,
                                  lambda st: str(st.get("phase", "")).startswith("Downloading")])
        self.assertEqual(len(r["interrupts"]), 2)
        self.assertEqual(r["code"], 1)
        self.assertDestroyedOnce(r)
        self.assertIn("interrupted (Ctrl+C)", r["status_json"]["final"])
        self.assertLess(r["ended"] - r["interrupts"][1], 3, "the second Ctrl+C does not wait for the download")

    def test_slow_upload_rotates(self):
        r = self.s.run(self.job(), [offer(1, 11), offer(2, 12)], {11: "slowup", 12: "ok"})
        self.assertEqual(r["code"], 0, r["out"])
        self.assertEqual(r["creates"], ["1", "2"]); self.assertDestroyedOnce(r)
        self.assertEqual(len(r["files"]), 8)
        skip = self.s.skips()["11"]
        self.assertIn("upload", skip["reason"])
        self.assertEqual(skip["project"], "vastrun-dummy")
        self.assertRegex(skip["date"], r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d$")
        self.assertEqual(r["status_json"]["last_drop"]["machine_id"], 11)
        self.assertIn("Mbit/s", r["status_json"]["last_drop"]["reason"])
        self.assertTrue(any("attempt 2/5" in l for l in r["status"].splitlines()))

    def test_loading_rotates(self):
        r = self.s.run(self.job(), [offer(3, 13), offer(4, 14)], {13: "loading", 14: "ok"})
        self.assertEqual(r["code"], 0); self.assertEqual(r["creates"], ["3", "4"]); self.assertDestroyedOnce(r)
        self.assertIn("still loading", self.s.skips()["13"]["reason"])

    def test_stall_rotates(self):
        """A stalled job: what is done is downloaded, the host dropped, the next host does the rest."""
        r = self.s.run(self.job(), [offer(8, 18), offer(9, 19)], {18: "stall", 19: "ok"})
        self.assertEqual(r["code"], 0, r["out"]); self.assertEqual(r["creates"], ["8", "9"]); self.assertDestroyedOnce(r)
        self.assertEqual(len(r["files"]), 8)
        self.assertIn("stalled", self.s.skips()["18"]["reason"])

    def test_skip_list_is_global(self):
        """A machine put on the list by one project is not rented by another."""
        from vastrun import skips
        skips.add(11, "bad in another project", project="hdfyer-mobile")
        r = self.s.run(self.job(), [offer(1, 11), offer(5, 15)], {15: "ok"})
        self.assertEqual(r["creates"], ["5"]); self.assertEqual(r["code"], 0); self.assertDestroyedOnce(r)

    def test_skip_geo_default(self):
        r = self.s.run(self.job(), [offer(6, 16, geo="New Mexico, US"), offer(7, 17, geo="Japan, JP")], {17: "ok"})
        self.assertEqual(r["creates"], ["7"]); self.assertDestroyedOnce(r)

    def test_max_attempts(self):
        r = self.s.run(self.job(), [offer(40 + k, 50 + k) for k in range(3)], {50 + k: "loading" for k in range(3)},
                       "--max-attempts", "2")
        self.assertEqual(r["creates"], ["40", "41"]); self.assertDestroyedOnce(r)
        self.assertEqual(r["code"], 1); self.assertIn("2 attempts used", r["status_json"]["final"])

    def test_nothing_to_do_and_dry_run(self):
        job = self.job()
        r = self.s.run(job, [offer(1, 11)], {}, "--dry-run")
        self.assertEqual(r["code"], 0); self.assertEqual(r["creates"], [])
        self.assertIn("Dry run: would upload 0 MB, rent 40 GB disk", r["out"])
        self.s.run(job, [offer(1, 11)], {})
        r = self.s.run(job, [offer(1, 11)], {})
        self.assertEqual(r["creates"], []); self.assertIn("Nothing to do.", r["out"])


if __name__ == "__main__":
    unittest.main()
