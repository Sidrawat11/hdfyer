"""Stand-ins for vastai and ssh, and a dummy job, so the runner can be exercised end to end with no network, no GPU and
no money. Projects use it to test their own job definitions the same way.

    with StandIn(tmp) as s:
        r = s.run(DummyJob(tmp / "job"), [offer(1, 11), offer(2, 12)], {11: "slowup"})
        assert r["code"] == 0 and r["destroys"] == len(r["creates"])

Each stand-in machine behaves as its scenario says: "ok", "loading" (never starts), "slowup" (upload throttled to
~0.2 MB/s), "slowdown" (download throttled to ~20 kB/s), "stall" (the job stops reporting after its first item).
The stand-in ssh runs every remote command locally in bash; each new instance starts from an empty remote directory.

Every stand-in "host" is this machine, so the runner's `pgrep -f` / `pkill -f` on the job's process pattern acts on
everything here. A job tested this way should name its script by {self.remote_dir}/... in command() (StandIn gives
each test its own remote_dir), so the default pattern matches that job's worker and nothing else.
"""
import argparse, contextlib, io, json, os, signal, subprocess, sys, threading, time
from pathlib import Path

from . import plan, runner, vast

FAKE_VASTAI = r'''#!/usr/bin/env python3
import json, os, shutil, sys
d = os.environ["FAKE_DIR"]; sc = json.load(open(os.path.join(d, "scenario.json")))
a = [x for x in sys.argv[1:] if x != "--raw"]
open(os.path.join(d, "vastai.log"), "a").write(" ".join(a) + "\n")
state_p = os.path.join(d, "state.json")
state = json.load(open(state_p)) if os.path.exists(state_p) else {}
def behavior(iid):
    return sc["behavior"].get(str(state.get(str(iid))), "ok")
if a[:2] == ["search", "offers"]:
    print(json.dumps(sc["offers"]))
elif a[:2] == ["create", "instance"]:
    offer = next(o for o in sc["offers"] if str(o["id"]) == a[2])
    iid = 1000 + len(state); state[str(iid)] = offer["machine_id"]; json.dump(state, open(state_p, "w"))
    shutil.rmtree(os.environ["FAKE_REMOTE"], ignore_errors=True); os.makedirs(os.environ["FAKE_REMOTE"])
    print(json.dumps({"success": True, "new_contract": iid}))
elif a[:2] == ["show", "instance"]:
    print(json.dumps({"actual_status": "loading" if behavior(a[2]) == "loading" else "running"}))
elif a[0] == "ssh-url":
    print(f"ssh://root@m{state[a[1]]}:22")
elif a[:2] == ["destroy", "instance"]:
    print("destroyed")
else:
    print("{}")
'''

FAKE_SSH = r'''#!/bin/bash
for a; do prev="$last"; last="$a"; done
[[ " $* " == *" -O "* ]] && exit 0
machine="${prev#root@m}"
mode=$(python3 -c "import json,sys; print(json.load(open('$FAKE_DIR/scenario.json'))['behavior'].get(sys.argv[1], 'ok'))" "$machine")
export FAKE_MODE="$mode"
throttle() { python3 -c "
import sys, time
while True:
    b = sys.stdin.buffer.read($1)
    if not b: break
    sys.stdout.buffer.write(b); sys.stdout.buffer.flush(); time.sleep(0.1)"; }
if [ "$mode" = slowup ] && [[ "$last" == *"tar xf -"* ]]; then
  throttle 20000 | bash -c "$last"; exit $?
fi
if [ "$mode" = slowdown ] && [[ "$last" == *"tar cf -"* ]]; then
  bash -c "$last" | throttle 2000; exit ${PIPESTATUS[0]}
fi
exec bash -c "$last"
'''

DUMMY_WORKER = r'''import argparse, json, os, sys, time
ap = argparse.ArgumentParser(); ap.add_argument("--delay", type=float, default=0.02); ap.add_argument("--size", type=int, default=3000)
a = ap.parse_args()
todo = json.load(open("todo.json")); mode = os.environ.get("FAKE_MODE", "ok")
p = {"phase": "working", "total": len(todo), "done": 0, "skipped": 0}
def save():
    json.dump(p, open("progress.tmp", "w")); os.replace("progress.tmp", "progress.json")
save()
for k, out in enumerate(todo):
    if mode == "stall" and k == 1:
        time.sleep(600)
    dst = os.path.join("out", out); os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        p["skipped"] += 1
    else:
        time.sleep(a.delay)
        open(dst + ".tmp", "wb").write(os.urandom(a.size)); os.replace(dst + ".tmp", dst)
    p["done"] += 1; save()
p["phase"] = "finished"; save()
'''


class DummyJob(runner.Job):
    """n small random files, made one every `delay` seconds by a worker that keeps progress.json. Uploads the worker,
    the todo list and an input blob of upload_bytes (big enough for the upload speed to be judged)."""
    name, unit, fetch = "vastrun-dummy", "files", ("*.bin",)

    def __init__(self, workdir, n=8, delay=0.02, size=3000, upload_bytes=400_000, packages=("tqdm",)):
        self.workdir, self.n, self.delay, self.size, self.packages = Path(workdir), n, delay, size, tuple(packages)
        self.workdir.mkdir(parents=True, exist_ok=True)
        (self.workdir / "dummy_worker.py").write_text(DUMMY_WORKER)
        (self.workdir / "blob.bin").write_bytes(os.urandom(upload_bytes))

    def outputs(self):
        return [f"part/{k:03d}.bin" for k in range(self.n)]

    def uploads(self, todo):
        (self.workdir / "todo.json").write_text(json.dumps(todo))
        return {"dummy_worker.py": str(self.workdir / "dummy_worker.py"), "todo.json": str(self.workdir / "todo.json"),
                "in/blob.bin": str(self.workdir / "blob.bin")}

    def command(self, python, todo):
        # By absolute path: on the stand-in every "host" is this machine, so the pattern that finds (and stops) the
        # worker must not match anything else running here (see StandIn).
        return f"PYTHONUNBUFFERED=1 {python} {self.remote_dir}/dummy_worker.py --delay {self.delay} --size {self.size} > worker.log 2>&1"

    def estimate_bytes(self, todo):
        return self.size * len(todo)


def offer(oid, machine, geo="Spain, ES", dph=36.0, gpu="H200_NVL"):
    return {"id": oid, "machine_id": machine, "geolocation": geo, "gpu_name": gpu, "dph_total": dph}


class StandIn:
    """Puts the stand-in vastai and ssh first on PATH, the skip list in tmp/skips.json, and shrinks every limit to
    fractions of a second. Undone on exit."""

    LIMITS = dict(LOADING_LIMIT_S=1.0, SSH_LIMIT_S=2.0, UPLOAD_WINDOW_S=0.5, STALL_LIMIT_S=1.5, MIN_RENT_H=0.0001)

    def __init__(self, tmp):
        self.tmp = Path(tmp)
        self.bin = self.tmp / "bin"; self.bin.mkdir(parents=True, exist_ok=True)
        for name, body in (("vastai", FAKE_VASTAI), ("ssh", FAKE_SSH)):
            (self.bin / name).write_text(body); (self.bin / name).chmod(0o755)
        self.remote = self.tmp / "remote"
        self.skip_file = self.tmp / "skips.json"
        self.installs = []
        self.saved = {}

    def patch(self, mod, **kw):
        for k, v in kw.items():
            self.saved.setdefault((mod, k), getattr(mod, k)); setattr(mod, k, v)

    def __enter__(self):
        def install(ssh, py, tv, packages, *a, **k):
            self.installs.append(tuple(packages))
            return {"python": py, "torch": tv, "cuda": True, "torchvision": "0.25.0"}
        self.patch(plan, **self.LIMITS)
        self.patch(vast, RUNNING_POLL_S=0.1, LAUNCH_POLL_S=0.05, find_python=lambda ssh: (sys.executable, "2.10.0+cu128"), install_packages=install)
        self.patch(runner, POLL_S=0.1, STATUS_EVERY_S=0.25, DOWNLOAD_SLACK_S=0.5, OFFER_RETRY_S=0)
        self.env = {k: os.environ.get(k) for k in ("PATH", "FAKE_DIR", "FAKE_REMOTE", "VASTRUN_SKIP_FILE")}
        os.environ.update(PATH=f"{self.bin}:{os.environ['PATH']}", FAKE_DIR=str(self.tmp), FAKE_REMOTE=str(self.remote),
                          VASTRUN_SKIP_FILE=str(self.skip_file))
        return self

    def __exit__(self, *exc):
        for (mod, k), v in self.saved.items():
            setattr(mod, k, v)
        for k, v in self.env.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        for sig in (signal.SIGTERM,) + ((signal.SIGHUP,) if hasattr(signal, "SIGHUP") else ()):
            signal.signal(sig, signal.SIG_DFL)
        subprocess.run(["pkill", "-f", str(self.remote)], capture_output=True)  # a stalled stand-in worker

    def skips(self):
        try:
            with open(self.skip_file) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def run(self, job, offers, behavior, *args, out="out", interrupt=(), main=None):
        """Runs the job with --auto against the scenario. interrupt: predicates on status.json; when one first holds,
        SIGINT (Ctrl+C) is sent, once per predicate, in order. main: a project's own entry point (called with no
        arguments after sys.argv is set) instead of runner.run. Returns what happened."""
        (self.tmp / "scenario.json").write_text(json.dumps({"offers": offers, "behavior": {str(k): v for k, v in behavior.items()}}))
        for f in ("vastai.log", "state.json"):
            (self.tmp / f).unlink(missing_ok=True)
        out_dir = self.tmp / out
        argv = ["--auto", "--out", str(out_dir), *args]
        if job is not None:
            job.remote_dir = str(self.remote)
        stop, sent = threading.Event(), []

        def watch():
            pending = list(interrupt)
            while pending and not stop.is_set():
                try:
                    with open(out_dir / "status.json") as f:
                        st = json.load(f)
                except (OSError, ValueError):
                    st = None
                if st is not None and pending[0](st):
                    pending.pop(0); sent.append(time.time()); os.kill(os.getpid(), signal.SIGINT)
                time.sleep(0.02)
        watcher = threading.Thread(target=watch, daemon=True)
        cwd, buf, t = os.getcwd(), io.StringIO(), time.time()
        watcher.start()
        try:
            with contextlib.redirect_stdout(buf):
                if main is not None:
                    sys.argv = ["job.py", *argv]
                    code = main()
                else:
                    a = runner.add_arguments(argparse.ArgumentParser()).parse_args(argv)
                    code = runner.run(job, a, str(out_dir))
        except KeyboardInterrupt:
            code = 130
        finally:
            stop.set(); watcher.join(2)
            os.chdir(cwd)
        log = (self.tmp / "vastai.log").read_text() if (self.tmp / "vastai.log").exists() else ""
        status = (out_dir / "status.log").read_text() if (out_dir / "status.log").exists() else ""
        st = json.loads((out_dir / "status.json").read_text()) if (out_dir / "status.json").exists() else {}
        files = runner.local_sizes(str(out_dir), job.fetch) if job is not None else {}
        return {"code": code, "out": buf.getvalue(), "creates": [l.split()[2] for l in log.splitlines() if l.startswith("create instance")],
                "destroys": log.count("destroy instance"), "status": status, "status_json": st, "secs": time.time() - t,
                "files": files, "interrupts": sent, "ended": time.time()}
