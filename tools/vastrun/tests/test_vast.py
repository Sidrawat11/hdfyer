"""The Vast helpers: the interpreter probe, the safe install, ssh options and waits, detached launch. Remote commands run
locally through a stand-in ssh; nothing touches the network."""
import os, shlex, subprocess, tempfile, time, unittest
from pathlib import Path

from vastrun import vast

PKGS = ("spandrel==0.4.2", "tqdm")


class Probe(unittest.TestCase):
    def test_order(self):
        script = vast.probe_script()
        order = [script.find(c) for c in ("bash -lc python", "bash -lc python3", "/opt/conda/bin/python", "/opt/venv/bin/python",
                                          "/usr/local/bin/python", "which -a python3")]
        self.assertTrue(all(k >= 0 for k in order) and order == sorted(order),
                        "login shell first, then /opt/conda, /opt/venv, /usr/local, then every python3 on PATH")
        self.assertTrue(script.startswith("bash -c '") and "torch.cuda.is_available()" in script and script.endswith("exit 1'"))

    def test_parse(self):
        self.assertEqual(vast.parse_probe("PYTRIED /usr/bin/python3: ModuleNotFoundError\nPYPROBE /opt/conda/bin/python 2.10.0+cu128 True\n"),
                         ("/opt/conda/bin/python", "2.10.0+cu128"))
        self.assertIsNone(vast.parse_probe("PYPROBE /usr/bin/python3 2.10.0 False"))
        self.assertIsNone(vast.parse_probe("PYPROBE python 2.10.0 True"), "a relative path is not an answer")
        self.assertIsNone(vast.parse_probe(""))
        self.assertEqual(vast.on_host(["ssh", "-p", "22", "root@h"], "x"), ["ssh", "-p", "22", "-n", "root@h", "x"])

    def test_script_against_fake_interpreters(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            fakes = {"notorch": "echo \"ModuleNotFoundError: No module named 'torch'\" >&2; exit 1",
                     "nocuda": 'echo "PYPROBE $0 2.10.0 False"', "good": 'echo "PYPROBE $0 2.10.0+cu128 True"'}
            for name, body in fakes.items():
                (tmp / name).write_text("#!/bin/sh\n" + body + "\n"); (tmp / name).chmod(0o755)
            old, env = (vast.PY_LOGIN, vast.PY_PATHS), {**os.environ, "PATH": "/usr/bin:/bin"}
            try:
                vast.PY_LOGIN = ()
                vast.PY_PATHS = (str(tmp / "missing"), str(tmp / "notorch"), str(tmp / "nocuda"), str(tmp / "good"))
                r = subprocess.run(["sh", "-c", vast.probe_script()], capture_output=True, text=True, env=env)
                tried = [l.split(":")[0] for l in r.stdout.splitlines() if l.startswith("PYTRIED")]
                self.assertEqual(r.returncode, 0)
                self.assertEqual(vast.parse_probe(r.stdout), (str(tmp / "good"), "2.10.0+cu128"))
                self.assertEqual(tried, [f"PYTRIED {tmp / n}" for n in ("missing", "notorch", "nocuda")])
                vast.PY_PATHS = (str(tmp / "notorch"),)
                r = subprocess.run(["sh", "-c", vast.probe_script()], capture_output=True, text=True, env=env)
                self.assertEqual(r.returncode, 1)
                self.assertIsNone(vast.parse_probe(r.stdout))
                self.assertIn(f"PYTRIED {tmp / 'notorch'}: ModuleNotFoundError", r.stdout)
            finally:
                vast.PY_LOGIN, vast.PY_PATHS = old


class Install(unittest.TestCase):
    def test_command(self):
        pip = vast.pip_command("/usr/bin/python", PKGS)
        self.assertTrue(pip.startswith("/usr/bin/python -m pip install -q --no-deps --break-system-packages "))
        self.assertEqual(pip.split("--break-system-packages ")[1].split(), list(PKGS))
        self.assertTrue(vast.pip_command("/opt/my py/python", ["tqdm"]).startswith("'/opt/my py/python' -m pip"))

    def test_recheck(self):
        after = vast.parse_check("Warning: x\nPYCHECK /usr/bin/python 2.10.0+cu128 True 0.25.0+cu128\n")
        self.assertEqual(after, {"python": "/usr/bin/python", "torch": "2.10.0+cu128", "cuda": True, "torchvision": "0.25.0+cu128"})
        self.assertIsNone(vast.install_problem("/usr/bin/python", "2.10.0+cu128", after))
        self.assertIn("changed", vast.install_problem("/usr/bin/python", "2.9.1+cu128", after))
        self.assertIn("CUDA", vast.install_problem("/usr/bin/python", "2.10.0+cu128", {**after, "cuda": False}))
        self.assertIsNone(vast.parse_check("ModuleNotFoundError: No module named 'torchvision'"))
        self.assertIsNotNone(vast.install_problem("/usr/bin/python", "2.10.0+cu128", None))

    def test_on_stand_in_host(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ssh = _fake_ssh(tmp)
            for name, torch_after in (("steady", "2.10.0+cu128"), ("swapped", "2.11.0+cu130")):
                (tmp / name).write_text(f'#!/bin/sh\n[ "$1" = "-m" ] && {{ echo "$@" > {tmp}/{name}.pip; exit 0; }}\n'
                                        f'echo "PYCHECK $0 {torch_after} True 0.25.0"\n'); (tmp / name).chmod(0o755)
            got = vast.install_packages(ssh, str(tmp / "steady"), "2.10.0+cu128", PKGS, log=str(tmp / "pip.log"))
            pip_args = (tmp / "steady.pip").read_text().split()
            self.assertEqual(got, {"python": str(tmp / "steady"), "torch": "2.10.0+cu128", "cuda": True, "torchvision": "0.25.0"})
            self.assertEqual(pip_args[:5], ["-m", "pip", "install", "-q", "--no-deps"])
            self.assertIn("spandrel==0.4.2", pip_args)
            with self.assertRaisesRegex(RuntimeError, "torch changed from 2.10.0\\+cu128 to 2.11.0\\+cu130"):
                vast.install_packages(ssh, str(tmp / "swapped"), "2.10.0+cu128", PKGS, log=str(tmp / "pip.log"))


class Ssh(unittest.TestCase):
    def test_options(self):
        args = vast.ssh_args("root@h", 2222)
        opts = [args[k + 1] for k, a in enumerate(args) if a == "-o"]
        self.assertIn("ConnectTimeout=10", opts); self.assertIn("BatchMode=yes", opts)
        self.assertFalse(any(o.startswith("Control") for o in opts), "no multiplexing on the plain command")
        self.assertEqual(args[-1], "root@h"); self.assertEqual(args[args.index("-p") + 1], "2222")
        muxed = vast.with_control(args, "/tmp/c-%C")
        self.assertEqual(muxed[-1], "root@h"); self.assertIn("ControlPath=/tmp/c-%C", muxed)
        self.assertEqual(muxed[:len(args) - 1], args[:-1])
        self.assertEqual(vast.ssh_failure(255, "Warning: x\nroot@h: Permission denied (publickey).\n"), "root@h: Permission denied (publickey).")
        self.assertEqual(vast.ssh_failure(255, ""), "ssh exited with 255")

    def test_drop_machines(self):
        offers = [{"id": 1, "machine_id": 7}, {"id": 2, "machine_id": 8}, {"id": 3}]
        self.assertEqual([o["id"] for o in vast.drop_machines(offers, ["7"])], [2, 3])

    def test_hanging_attempt_is_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            hang = tmp / "ssh_hang"
            hang.write_text(f'#!/bin/bash\nn=$(cat {tmp}/cnt 2>/dev/null || echo 0); echo $((n+1)) > {tmp}/cnt\n'
                            f'[ "$n" -lt 2 ] && exec sleep 100\nexit 0\n'); hang.chmod(0o755)
            fails, t = [], time.time()
            vast.wait_ssh([str(hang), "host"], tries=5, attempt_timeout=1, pause_s=0, on_fail=lambda k, why: fails.append((k, why)))
            self.assertEqual(fails, [(1, "no answer within 1 s"), (2, "no answer within 1 s")])
            self.assertLess(time.time() - t, 5)
            self.assertEqual((tmp / "cnt").read_text().strip(), "3")

    def test_denied_host_fails_saying_why(self):
        with tempfile.TemporaryDirectory() as tmp:
            denied = Path(tmp) / "ssh_denied"
            denied.write_text('#!/bin/bash\necho "root@h: Permission denied (publickey)." >&2\nexit 255\n'); denied.chmod(0o755)
            fails = []
            with self.assertRaisesRegex(RuntimeError, r"Permission denied \(publickey\)"):
                vast.wait_ssh([str(denied), "host"], tries=2, attempt_timeout=5, pause_s=0, on_fail=lambda k, why: fails.append(why))
            self.assertEqual(fails, ["root@h: Permission denied (publickey)."] * 2)


class Launch(unittest.TestCase):
    def test_command_form(self):
        line = vast.detached_command("python w.py --a 1 > worker.log 2>&1", cwd="/workspace/m")
        self.assertEqual(shlex.split(line), ["setsid", "nohup", "bash", "-c", "cd /workspace/m && python w.py --a 1 > worker.log 2>&1",
                                             ">", "/dev/null", "2>&1", "<", "/dev/null", "&"])
        self.assertEqual(vast.pgrep_command("teacher_worker.py"), "pgrep -f '[t]eacher_worker.py'")

    def test_start_detached(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ssh = _fake_ssh(tmp)
            tag = f"fake_worker_{os.getpid()}"
            (tmp / f"{tag}.sh").write_text("sleep 120\n")
            (tmp / "progress.json").write_text("{}")
            t = time.time()
            try:
                vast.start_detached(ssh, f"bash {tag}.sh > worker.log 2>&1", f"{tag}.sh", cwd=str(tmp), before=f"rm -f {tmp}/progress.json")
                took = time.time() - t
                alive = subprocess.run(["pgrep", "-f", f"{tag}.sh"], capture_output=True).returncode == 0
            finally:
                subprocess.run(["pkill", "-f", f"{tag}.sh"])
            self.assertLess(took, 5); self.assertTrue(alive); self.assertFalse((tmp / "progress.json").exists())
            # the form that hung a real run: the && chain behind the & keeps ssh's stdout open (the stand-in shows it)
            (tmp / f"{tag}_old.sh").write_text("sleep 120\n")
            try:
                with self.assertRaises(subprocess.TimeoutExpired):
                    subprocess.run(ssh[:-1] + ["-n", ssh[-1], f"rm -f {tmp}/x && setsid bash -c 'bash {tmp}/{tag}_old.sh' > /dev/null 2>&1 < /dev/null &"],
                                   capture_output=True, timeout=3)
            finally:
                subprocess.run(["pkill", "-f", f"{tag}_old.sh"])
            # a job that is already finished by the first check counts as started when it left its progress file
            t = time.time()
            vast.start_detached(ssh, f"echo '{{}}' > {tmp}/quick.json", f"{tag}_quick", cwd=str(tmp), before=f"rm -f {tmp}/quick.json",
                                started_file=str(tmp / "quick.json"))
            self.assertLess(time.time() - t, 5)
            (tmp / "dead.log").write_text("Traceback: boom\n")
            t = time.time()
            with self.assertRaisesRegex(RuntimeError, "(?s)is not running.*Traceback: boom"):
                vast.start_detached(ssh, "true", f"{tag}_never", cwd=str(tmp), log=str(tmp / "dead.log"), wait_s=1)
            self.assertLess(time.time() - t, 5)


def _fake_ssh(tmp):
    """Runs the command with bash, like root's login shell on the instance (dash would not show the && ... & hang)."""
    fake = Path(tmp) / "ssh"
    fake.write_text('#!/bin/bash\nfor a; do last="$a"; done\nexec bash -c "$last"\n'); fake.chmod(0o755)
    return [str(fake), "host"]


if __name__ == "__main__":
    unittest.main()
