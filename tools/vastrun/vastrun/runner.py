"""The job runner: rents a host, uploads, installs, starts the job's command detached, follows its progress.json,
downloads the outputs and destroys the host, however the attempt ends. With --auto, a bad host is destroyed, put on the
global skip list and the next offer rented, all under one spend cap.

A job declares what is specific to it (see Job); everything else is here. Typical script:

    ap = argparse.ArgumentParser(); vastrun.add_arguments(ap, gpus="H100_SXM", max_usd=5)
    a = ap.parse_args()
    sys.exit(vastrun.run(MyJob(a), a, out="data/my-output"))
"""
import argparse, io, json, os, shlex, shutil, signal, subprocess, sys, tarfile, tempfile, threading, time

from . import plan, skips as skiplist, vast

POLL_S = 5            # remote progress poll
STATUS_EVERY_S = 60   # status.log line interval
DOWNLOAD_SLACK_S = 120   # kept in reserve beyond the expected download time when deciding to stop work
DOWNLOAD_TRIES = 3
OFFER_RETRY_S = 600   # --auto: keep searching this long when no offer matches


# ---------------------------------------------------------------- the job interface
class Job:
    """What a job declares. Paths in outputs() and fetch are relative to out/ (remote: <remote_dir>/out, local: --out).

    Required: name, outputs(), uploads(todo), command(python, todo). The remote command runs in remote_dir with the
    instance's torch interpreter, writes its outputs under out/ (each to a temp name, renamed when complete) and keeps
    progress.json in remote_dir up to date: {"phase": str, "done": int, "total": int}, phase "finished" when done or
    "error" (with "error": traceback) when it failed. Optional "skipped": items it found already done.
    """
    name = "vastrun-job"          # instance label, and "project" on skip-list entries
    unit = "items"                # what outputs() counts, for messages and status.json keys (<unit>_downloaded ...)
    packages = ()                 # pip install --no-deps into the image's Python; torch and CUDA are re-checked after
    fetch = ("*",)                # globs of files under out/ to download; temp (.tmp, .part) and status files never
    remote_dir = "/workspace/job"
    work_phase = "work"           # the working phase's key in the attempt record's phase_seconds
    process = None                # pgrep pattern for the remote command; default: its first *.py word as written
    offer_filters = ("num_gpus=1 verified=true rentable=true direct_port_count>=1 reliability>0.98 "
                     "inet_down>=300 inet_up>=200 cuda_max_good>=12.8 cpu_ram>=32")

    def outputs(self):
        """Every output path the finished job has (relative). Resume: those not already in --out are the todo."""
        raise NotImplementedError

    def uploads(self, todo):
        """{path relative to remote_dir: local file} to send for these outputs (code, inputs, a todo list...)."""
        raise NotImplementedError

    def command(self, python, todo):
        """The remote shell command (run in remote_dir); python is the absolute path of the torch interpreter."""
        raise NotImplementedError

    def done(self, out):
        """{output path: bytes} already here. Default: the fetched files under out, non-empty, temp names excluded."""
        return local_sizes(out, self.fetch)

    # optional hooks
    def estimate_bytes(self, todo):
        """Expected download for these outputs: sizes the instance disk and the reserve kept for downloading."""
        return 0

    def preflight(self, todo, out):
        """Checks before renting (and before a dry run's plan line), e.g. free disk; raise SystemExit to refuse."""

    def describe(self, progress):
        """Live-view text for a progress.json (None before the first one)."""
        if not progress:
            return f"Starting {self.name} on the server…"
        p = progress
        return f"{p['phase']} {min(p['done'] + 1, p['total'])}/{p['total']}" if p["done"] < p["total"] else f"{p['phase']} done"

    def note(self, progress):
        """A one-off line for the log when this returns something new (e.g. a choice the worker made)."""
        return None

    def attempt_ended(self, run, out):
        """Called after every attempt (the instance is gone) with its record: e.g. to write a manifest."""


# ---------------------------------------------------------------- live view
class Live:
    """Status lines redrawn in place: phase, progress bar with ETA, spend across all hosts, attempt and host.
    Log lines scroll above it. Also feeds the status log (status.log / status.json) once a minute and on events."""

    def __init__(self, max_usd, max_hours, max_attempts, t0=None):
        self.tty = sys.stdout.isatty()
        self.max_usd, self.max_hours, self.max_attempts = max_usd, max_hours, max_attempts
        self.t0 = time.time() if t0 is None else t0      # job start, for --max-hours
        self.phase, self.done, self.total, self.unit = "", 0, 0, None
        self.phase_t0 = time.time()
        self.eta = None
        self.dph, self.gpu, self.t_bill, self.t_end = 0.0, "", None, None
        self.attempt, self.offer, self.last_drop, self.spent_before = 0, None, None, 0.0
        self.sent = self.received = 0
        self.samples = []                                 # (time, bytes) for the transfer speed
        self.drawn, self.last_plain = 0, 0.0
        self.lock = threading.RLock()
        self.status = None                                # plan.StatusLog
        self.guard = None                                 # called while waiting; raises to stop the attempt

    def new_host(self, offer, attempt):
        self.offer, self.attempt = offer, attempt
        self.dph, self.gpu = float(offer["dph_total"]), offer.get("gpu_name", "")
        self.t_bill = self.t_end = None
        self.sent = self.received = 0  # bytes, for the host's per-GB traffic charges

    def traffic_usd(self, sent=None, received=None):
        """Per-GB charges: inet_down_cost for what we upload to the host, inet_up_cost for what we download."""
        o = self.offer or {}
        sent = self.sent if sent is None else sent
        received = self.received if received is None else received
        return sent / 1e9 * float(o.get("inet_down_cost") or 0) + received / 1e9 * float(o.get("inet_up_cost") or 0)

    def spent_current(self):
        return plan.spend(self.dph, self.billed_s()) + self.traffic_usd()

    def spent(self):
        """All hosts of this job so far, the current one included."""
        return self.spent_before + self.spent_current()

    def billed_s(self):
        return ((self.t_end or time.time()) - self.t_bill) if self.t_bill else 0.0

    def start(self, phase, unit=None):
        """A new phase: its own elapsed time, bar and ETA. Also a line in the status log."""
        self.phase, self.phase_t0, self.done, self.total, self.eta, self.unit = phase, time.time(), 0, 0, None, unit
        self.samples = []
        self.draw(force=True)
        if self.status:
            self.status.write()

    def set(self, phase=None, done=None, total=None, eta=None):
        """Updates within the current phase (the text may change, e.g. the item number)."""
        for k, v in (("phase", phase), ("done", done), ("total", total), ("eta", eta)):
            if v is not None:
                setattr(self, k, v)
        self.draw()

    def eta_now(self):
        if not self.total:
            return None
        return self.eta if self.eta is not None else plan.eta_s(self.done, self.total, time.time() - self.phase_t0)

    def speed_mb_s(self):
        """Transfer speed over the last ~10 s, for upload and download phases."""
        if self.unit != "bytes" or len(self.samples) < 2:
            return None
        (t0, b0), (t1, b1) = self.samples[0], self.samples[-1]
        return (b1 - b0) / 1e6 / (t1 - t0) if t1 > t0 else None

    def lines(self):
        el = time.time() - self.phase_t0
        if self.total:
            prog = f"{plan.bar(self.done, self.total)}  ETA {plan.fmt_s(self.eta_now())}  elapsed {plan.fmt_s(el)}"
            sp = self.speed_mb_s()
            prog += f"  {sp:.1f} MB/s" if sp is not None else ""
        else:
            prog = f"elapsed {plan.fmt_s(el)}"
        money = (f"Spend ${self.spent():.2f} of ${self.max_usd:.2f} cap (all hosts)" + (f"  ·  {self.gpu} at ${self.dph:.2f}/h" if self.gpu else "")
                 + f"  ·  {plan.fmt_s(time.time() - self.t0)} of {plan.fmt_s(self.max_hours * 3600)}")
        o = self.offer or {}
        host = (f"Attempt {self.attempt}/{self.max_attempts}  ·  machine {o.get('machine_id', '-')} ({o.get('geolocation') or '?'})"
                if self.offer else f"Attempt -/{self.max_attempts}")
        if self.last_drop:
            host += f"  ·  previous host {self.last_drop['machine_id']} dropped: {self.last_drop['reason']}"
        return [self.phase, prog, money, host]

    def draw(self, force=False):
        with self.lock:
            if self.unit == "bytes":
                now = time.time()
                self.samples.append((now, self.done))
                self.samples = [x for x in self.samples if now - x[0] <= 10]
            lines = self.lines()
            if self.tty:
                cols = shutil.get_terminal_size((100, 20)).columns - 1
                out = ("\x1b[F" * self.drawn) + "".join("\x1b[2K" + l[:cols] + "\n" for l in lines)
                sys.stdout.write(out); sys.stdout.flush()
                self.drawn = len(lines)
            elif force or time.time() - self.last_plain >= 30:  # plain output (piped to a file): one line every 30 s
                print("  |  ".join(lines), flush=True); self.last_plain = time.time()
            if self.status:
                self.status.tick()

    def log(self, msg):
        with self.lock:
            if self.tty and self.drawn:
                sys.stdout.write("\x1b[F\x1b[2K" * self.drawn); self.drawn = 0
            print(msg, flush=True)
        self.draw(force=True)


def ticking(live, fn, every=1.0):
    """Runs fn() in a thread, redrawing the live view meanwhile (shows elapsed time during blocking calls).
    live.guard(), if set, is called every second and may raise to abandon the wait (the thread is left to die with
    the instance)."""
    box = {}
    th = threading.Thread(target=lambda: box.update(r=_try(fn)), daemon=True)
    th.start()
    while th.is_alive():
        live.draw(); th.join(every)
        if live.guard and th.is_alive():
            live.guard()
    if "e" in box["r"]:
        raise box["r"]["e"]
    return box["r"]["v"]


def _try(fn):
    try:
        return {"v": fn()}
    except BaseException as e:
        return {"e": e}


# ---------------------------------------------------------------- transfers
def local_sizes(out, fetch=("*",)):
    """{relative path: bytes} of finished outputs under out (temp, partial, hidden and status files left out)."""
    sizes = {}
    for dirpath, _, files in os.walk(out):
        for f in files:
            rel = os.path.relpath(os.path.join(dirpath, f), out).replace(os.sep, "/")
            if plan.wanted(rel, fetch):
                sizes[rel] = os.path.getsize(os.path.join(dirpath, f))
    return sizes


def free_bytes(path):
    p = os.path.abspath(path)
    while not os.path.exists(p):
        p = os.path.dirname(p)
    return shutil.disk_usage(p).free


class Counting(io.RawIOBase):
    """File wrapper counting bytes as they pass (for upload and download progress)."""

    def __init__(self, f, on_bytes, read=False):
        self.f, self.on_bytes, self.n, self._read = f, on_bytes, 0, read

    def readable(self):
        return self._read

    def writable(self):
        return not self._read

    def readinto(self, b):
        data = self.f.read(len(b))
        b[:len(data)] = data
        self.n += len(data); self.on_bytes(self.n)
        return len(data)

    def write(self, b):
        if self.f.closed:  # an aborted upload: tarfile flushes its buffer once more on cleanup
            return len(b)
        self.f.write(b)
        self.n += len(b); self.on_bytes(self.n)
        return len(b)


def upload(ssh, files, remote, on_bytes):
    """Streams {arcname: local path} as one tar into remote."""
    p = subprocess.Popen(vast.on_host(ssh, f"mkdir -p {shlex.quote(remote)} && tar xf - -C {shlex.quote(remote)}", stdin=True),
                         stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        tar = tarfile.open(fileobj=Counting(p.stdin, on_bytes), mode="w|")
        for arc, path in files.items():
            tar.add(path, arcname=arc)
        tar.close()
        p.stdin.close()
    except BaseException:
        p.kill()  # e.g. on_bytes judged the upload too slow
        raise
    with p.stderr:
        if p.wait() != 0:
            raise RuntimeError("upload failed: " + p.stderr.read().decode(errors="replace"))


def remote_sizes(ssh, remote, fetch):
    out = vast.sh(vast.on_host(ssh, f"cd {shlex.quote(remote)}/out 2>/dev/null && find . -type f -printf '%s %P\\n'"),
                  check=False, timeout=300)
    sizes = {}
    for line in out.splitlines():
        n, p = line.split(" ", 1)
        if plan.wanted(p, fetch):
            sizes[p] = int(n)
    return sizes


def download(ssh, paths, remote, out, on_bytes):
    """Fetches the given output paths as a tar stream; each file is written to a temp name and renamed when complete."""
    subprocess.run(vast.on_host(ssh, f"cat > {shlex.quote(remote)}/fetch.txt", stdin=True), input="\n".join(paths).encode(),
                   check=True, timeout=120)
    p = subprocess.Popen(vast.on_host(ssh, f"cd {shlex.quote(remote)}/out && tar cf - -T ../fetch.txt"),
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    got = 0
    try:
        with tarfile.open(fileobj=io.BufferedReader(Counting(p.stdout, on_bytes, read=True), 1 << 20), mode="r|") as tar:
            for m in tar:
                if not m.isfile():
                    continue
                dst = os.path.join(out, *m.name.split("/"))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with tar.extractfile(m) as src, open(dst + ".part", "wb") as f:
                    shutil.copyfileobj(src, f, 1 << 20)
                os.replace(dst + ".part", dst); got += 1
    finally:
        if p.poll() is None:
            p.kill()
        p.stdout.close()
    with p.stderr:
        if p.wait() != 0:
            raise RuntimeError("download failed: " + p.stderr.read().decode(errors="replace"))
    return got


# ---------------------------------------------------------------- command line
class BadHost(Exception):
    """This host is unusable (stuck, unreachable, slow, stalled): destroy it, skip its machine, rent the next."""


class Stop(Exception):
    """A cap, the deadline or Ctrl+C: stop renting; what is downloaded stays."""


def add_arguments(ap, gpus="H200,H200_NVL,H100_SXM,H100_NVL", max_dph=4.5, max_usd=10.0, max_hours=3.0, image=None):
    """The runner's flags, with the job's defaults. A job adds its own flags to the same parser."""
    ap.add_argument("--smoke", action="store_true", help="a small sample of the job (the job decides which)")
    ap.add_argument("--out", help="local output directory (the job sets the default)")
    ap.add_argument("--gpus", default=gpus, help="preference order (Vast gpu_name values)")
    ap.add_argument("--max-dph", type=float, default=max_dph, help="price cap, $ per hour")
    ap.add_argument("--max-usd", type=float, default=max_usd, help="hard spend cap for the whole job, all hosts together")
    ap.add_argument("--max-hours", type=float, default=max_hours, help="hard time cap for the whole job")
    ap.add_argument("--deadline", help="HH:MM local time: no new host after it; the current one stops and downloads")
    ap.add_argument("--geo", default="", help="country code filter, e.g. US")
    ap.add_argument("--skip-machine", action="append", default=[], metavar="ID",
                    help=f"never rent this Vast machine id (repeatable); hosts dropped by --auto go on the global skip list")
    ap.add_argument("--skip-geo", action="append", default=["New Mexico"], metavar="TEXT",
                    help="never rent where the location contains this text (repeatable; default: New Mexico)")
    ap.add_argument("--auto", action="store_true", help="no prompt; a bad host is destroyed, skipped from then on, and the next offer rented")
    ap.add_argument("--max-attempts", type=int, default=5, help="hosts to try at most (--auto)")
    ap.add_argument("--min-upload-mbps", type=float, default=50, help="a host uploading slower (megabits/s, first 30 s) is bad")
    ap.add_argument("--image", default=image or vast.DEFAULT_IMAGE)
    ap.add_argument("--dry-run", action="store_true", help="plan, estimate and disk check; rent nothing")
    ap.add_argument("--yes", action="store_true", help="no confirmation prompt")
    return ap


def _interrupted(*_):
    raise KeyboardInterrupt


def _catch_signals():
    signal.signal(signal.SIGINT, signal.default_int_handler)  # even if started with SIGINT ignored
    signal.signal(signal.SIGTERM, _interrupted)  # a closed terminal or kill also destroys the instance
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _interrupted)


def _ignore_signals():
    for sig in (signal.SIGINT, signal.SIGTERM) + ((signal.SIGHUP,) if hasattr(signal, "SIGHUP") else ()):
        signal.signal(sig, signal.SIG_IGN)


# ---------------------------------------------------------------- run
def run(job, a, out):
    """Runs the job until every output is in out, or a cap, the deadline, Ctrl+C or the attempts stop it.
    Returns 0 when everything is downloaded, 1 otherwise. The last status line is DONE or FAILED."""
    if not a.auto:
        a.max_attempts = 1
    outputs = job.outputs()
    todo = plan.pending(outputs, job.done(out))
    print(f"{len(outputs)} {job.unit} in the job, {len(outputs) - len(todo)} already downloaded, {len(todo)} to do -> {out}/")
    if not todo:
        print("Nothing to do.")
        return 0
    job.preflight(todo, out)
    if a.dry_run:
        up = sum(os.path.getsize(p) for p in job.uploads(todo).values())
        est = job.estimate_bytes(todo)
        print(f"Dry run: would upload {plan.fmt_bytes(up)}, rent {plan.remote_disk_gb(up, est)} GB disk, "
              f"caps ${a.max_usd:.2f} / {a.max_hours} h over at most {a.max_attempts} host(s).")
        return 0

    now = time.time()
    budget = plan.Budget(a.max_usd, a.max_hours, a.max_attempts, plan.parse_deadline(a.deadline, now), t0=now)
    live = Live(a.max_usd, a.max_hours, a.max_attempts, t0=now)
    R = argparse.Namespace(a=a, job=job, out=out, outputs=outputs, live=live, budget=budget, ctl="/tmp/vast-%C", dl_rate=None)
    live.status = plan.StatusLog(out, lambda: snapshot(R), every=STATUS_EVERY_S, unit=job.unit)
    _catch_signals()

    stop, left = None, todo
    try:
        live.start("Planning…")
        while True:
            todo = plan.pending(outputs, job.done(out))
            if not todo:
                break
            why = budget.why_not_rent(0.0, time.time())
            if why:
                stop = why; break
            skip = {**{m: {"reason": "--skip-machine"} for m in a.skip_machine}, **skiplist.load()}
            offer, disk, upload_files = find_offer(R, todo, skip)
            if not offer:
                stop = "no offer matched (try --max-dph, --gpus or fewer skips)"; break
            why = budget.why_not_rent(float(offer["dph_total"]), time.time())
            if why:
                stop = why; break
            if not (a.auto or a.yes):
                print(f"Offer: {offer['gpu_name']} at ${float(offer['dph_total']):.2f}/h in {offer.get('geolocation', '?')} "
                      f"(machine {offer.get('machine_id')}), {disk} GB disk. Caps: ${a.max_usd:.2f}, {a.max_hours} h.")
                if input("Rent it? [y/N] ").strip().lower() != "y":
                    stop = "not rented"; break
            try:
                result = attempt(R, offer, len(budget.attempts) + 1, todo, disk, upload_files)
            except BadHost as e:
                mid, reason = offer.get("machine_id"), str(e)
                skiplist.add(mid, reason, project=job.name, geolocation=offer.get("geolocation"), gpu=offer.get("gpu_name"),
                             dph=float(offer["dph_total"]))
                live.last_drop = {"machine_id": mid, "reason": reason, "location": offer.get("geolocation")}
                live.log(f"Dropped machine {mid} ({offer.get('geolocation')}): {reason}. Skipped from now on ({skiplist.path()}).")
                live.status.write()
                if not a.auto:
                    stop = f"bad host: {reason} (rerun with --auto to rotate hosts)"; break
                continue
            except Stop as e:
                stop = str(e); break
            if result != "done":
                stop = result; break
    except KeyboardInterrupt:
        stop = "interrupted (Ctrl+C)"
    finally:
        left = plan.pending(outputs, job.done(out))
        hosts = "; ".join(f"{x['machine_id']} ${x['cost_usd']:.2f}" + (f" dropped: {x['reason']}" if x["reason"] else "")
                          for x in budget.attempts) or "none"
        summary = (f"{len(outputs) - len(left)}/{len(outputs)} {job.unit} downloaded, ${budget.spent_before:.2f} spent over "
                   f"{len(budget.attempts)} host(s) [{hosts}]")
        final = ("DONE " if not left else f"FAILED ({stop or 'error'}) ") + summary
        live.offer, live.t_bill = None, None
        live.start(final)
        live.status.write(final=final)
    return 0 if not left else 1


def find_offer(R, todo, skip):
    """The cheapest acceptable offer for the preferred GPU types, the disk to rent and the files to upload; searches
    again for up to 10 min (--auto) when nothing matches."""
    a = R.a
    upload_files = R.job.uploads(todo)
    up_bytes = sum(os.path.getsize(p) for p in upload_files.values())
    disk = plan.remote_disk_gb(up_bytes, R.job.estimate_bytes(todo))
    t0 = time.time()
    while True:
        for g in [g.strip() for g in a.gpus.split(",") if g.strip()]:
            q = (f"gpu_name={g} {R.job.offer_filters} disk_space>={disk} dph_total<={a.max_dph}"
                 + (f" geolocation={a.geo}" if a.geo else ""))
            offer = plan.pick_offer(vast.search(q), skip, a.skip_geo)
            if offer:
                return offer, disk, upload_files
        if not a.auto or time.time() - t0 >= OFFER_RETRY_S:
            return None, disk, upload_files
        R.live.set("No acceptable offer right now; searching again in 60 s…")
        for _ in range(60):
            R.live.draw(); time.sleep(1)


def snapshot(R):
    """The status.json contents (see plan.status_line for the log line)."""
    live, o, unit = R.live, R.live.offer or {}, R.job.unit
    left = plan.pending(R.outputs, R.job.done(R.out))
    return {"attempt": live.attempt, "attempts": R.a.max_attempts, "machine_id": o.get("machine_id"),
            "location": o.get("geolocation"), "gpu": o.get("gpu_name"), "dph": float(o["dph_total"]) if o else None,
            "phase": live.phase, "done": live.done, "total": live.total, "unit": live.unit,
            "speed_mb_s": live.speed_mb_s(), "eta_s": live.eta_now(), "spent_usd": round(live.spent(), 2),
            "max_usd": R.a.max_usd, "last_drop": live.last_drop, f"{unit}_downloaded": len(R.outputs) - len(left),
            f"{unit}_total": len(R.outputs), "hosts": R.budget.attempts}


def process_pattern(job, command):
    """What pgrep looks for on the instance: the job's own pattern, or the first *.py word of its command as written
    (e.g. code/worker.py)."""
    if job.process:
        return job.process
    for word in shlex.split(command):
        if word.endswith(".py"):
            return word
    raise ValueError("set Job.process: the command has no *.py word to recognise it by")


def attempt(R, offer, n, todo, disk, upload_files):
    """One host from rent to destroy. Returns "done" when no output is left, or the reason it stopped early
    (cap, deadline, Ctrl+C). Raises BadHost (rotate), Stop, or anything else (a real error)."""
    a, job, live, budget, unit = R.a, R.job, R.live, R.budget, R.job.unit
    remote = job.remote_dir
    up_bytes = sum(os.path.getsize(p) for p in upload_files.values())
    est = job.estimate_bytes(todo)
    live.spent_before = budget.spent_before
    live.new_host(offer, n)
    dph, mid = live.dph, offer.get("machine_id")
    run = {"date": time.strftime("%Y-%m-%d %H:%M"), "attempt": n, "smoke": getattr(a, "smoke", False), "gpu": offer.get("gpu_name"),
           "dph": dph, "geolocation": offer.get("geolocation"), "machine_id": mid, "image": a.image, f"{unit}_requested": len(todo)}
    phases, t_phase = {}, [time.time(), None]

    def phase(name, text, unit=None):
        if t_phase[1]:
            phases[t_phase[1]] = round(time.time() - t_phase[0], 1)
        t_phase[:] = [time.time(), name]
        live.start(text, unit)

    def setup_guard():  # while setting up: any cap or the deadline ends the attempt (nothing to download yet)
        why = budget.must_stop(live.spent_current(), time.time())
        if why:
            raise Stop(why)

    iid, ssh, stopped_by, error, drop, caught = None, None, None, None, None, None
    try:
        live.guard = setup_guard
        phase("rent", f"Renting {offer.get('gpu_name')} on machine {mid} ({offer.get('geolocation')})…")
        iid = vast.rent(offer["id"], a.image, disk, job.name)
        live.t_bill = time.time(); run["instance"] = iid
        live.log(f"Attempt {n}: rented instance {iid} on machine {mid} ({offer.get('geolocation')}, {offer.get('gpu_name')}, "
                 f"${dph:.2f}/h). It is destroyed when this attempt ends, however it ends.")
        phase("start", "Waiting for the instance to start…")
        try:
            ticking(live, lambda: vast.wait_running(iid, timeout_s=plan.LOADING_LIMIT_S,
                                                    on_status=lambda st: live.set(f"Waiting for the instance to start… ({st or 'loading'})")))
        except RuntimeError as e:
            if "not running after" in str(e):
                raise BadHost(f"still loading after {plan.fmt_s(plan.LOADING_LIMIT_S)}") from None
            raise
        phase("ssh", "Waiting for SSH…")
        plain = ticking(live, lambda: vast.ssh_command(iid))
        last = {"why": ""}

        def ssh_failed(k, why):
            last["why"] = why
            live.set(f"Waiting for SSH… attempt {k} failed: {why}")
        try:
            ticking(live, lambda: vast.wait_ssh(plain, tries=10 ** 6, max_s=plan.SSH_LIMIT_S, on_fail=ssh_failed))
        except RuntimeError:
            raise BadHost(f"ssh not up {plan.fmt_s(plan.SSH_LIMIT_S)} after running ({last['why'] or 'no answer'})") from None
        ssh = vast.with_control(plain, R.ctl)  # multiplexed only now that a connection is known to work
        phase("python", "Finding the server's Python with torch…")
        try:
            py, torch_ver = ticking(live, lambda: vast.find_python(ssh))
        except subprocess.TimeoutExpired:
            raise BadHost("the Python probe timed out") from None
        run.update(python=py, torch=torch_ver)
        live.log(f"Server Python: {py} (torch {torch_ver}, CUDA available).")

        phase("upload", f"Uploading {plan.fmt_bytes(up_bytes)}", unit="bytes")
        live.set(total=up_bytes)
        t_up, judged = time.time(), [False]

        def on_up(nb):
            live.done = live.sent = nb
            if not judged[0]:
                slow = plan.upload_too_slow(nb, time.time() - t_up, a.min_upload_mbps)
                if slow is not None:
                    judged[0] = True
                    if slow:
                        raise BadHost(f"upload {nb * 8 / (time.time() - t_up) / 1e6:.0f} Mbit/s over its first "
                                      f"{plan.UPLOAD_WINDOW_S} s, under --min-upload-mbps {a.min_upload_mbps:g}")
        try:
            ticking(live, lambda: upload(ssh, upload_files, remote, on_up))
        except (RuntimeError, subprocess.TimeoutExpired, OSError) as e:
            raise BadHost(f"upload failed: {str(e).strip()[:200]}") from None
        up_rate = up_bytes / max(1.0, time.time() - t_up)
        run["upload_mb_s"] = round(up_rate / 1e6, 1)
        live.log(f"Uploaded {plan.fmt_bytes(up_bytes)} at {up_rate / 1e6:.1f} MB/s.")
        dl_rate = R.dl_rate or max(5e6, up_rate)  # download speed guess for the budget reserve until one is measured

        if job.packages:
            names = ", ".join(p.split("=")[0].split("<")[0].split(">")[0] for p in job.packages)
            phase("install", f"Installing {names} on the server")
            try:
                installed = ticking(live, lambda: vast.install_packages(ssh, py, torch_ver, job.packages, log=f"{remote}/pip.log"))
            except subprocess.TimeoutExpired:
                raise BadHost("pip install timed out") from None
            except RuntimeError as e:
                if "pip install failed" in str(e):
                    raise BadHost(f"pip install failed: {str(e).strip().splitlines()[-1][:200]}") from None
                raise
            run.update(torchvision=installed["torchvision"])
            live.log(f"Installed; torch {installed['torch']} with CUDA unchanged, torchvision {installed['torchvision']}.")
        command = job.command(py, todo)
        match = process_pattern(job, command)
        try:
            vast.start_detached(ssh, command, match, cwd=remote, before=f"rm -f {shlex.quote(remote)}/progress.json",
                                log=f"{remote}/worker.log", started_file=f"{remote}/progress.json")
        except subprocess.TimeoutExpired:
            raise BadHost("starting the job timed out") from None

        live.guard = None
        phase(job.work_phase, job.describe(None), unit=unit)
        poll = vast.on_host(ssh, f"cd {shlex.quote(remote)}; cat progress.json 2>/dev/null; echo; "
                                 f"{vast.pgrep_command(match)} > /dev/null && echo ALIVE || echo DEAD")
        t_first, done_first, dead_polls, last_note = None, 0, 0, None
        last_key, last_change = None, time.time()
        try:
            while True:
                try:
                    r = subprocess.run(poll, capture_output=True, text=True, timeout=60)
                    lines = r.stdout.strip().splitlines()
                except subprocess.TimeoutExpired:
                    lines = []
                alive = bool(lines) and lines[-1] == "ALIVE"
                try:
                    prog = json.loads(lines[0]) if len(lines) > 1 else None
                except json.JSONDecodeError:
                    prog = None
                if prog:
                    done, total, skipped = prog.get("done", 0), prog.get("total", 0), prog.get("skipped", 0)
                    if (prog.get("phase"), done) != last_key:
                        last_key, last_change = (prog.get("phase"), done), time.time()
                    if t_first is None and done > skipped:
                        t_first, done_first = time.time(), done
                    eta = plan.eta_s(done - done_first, total - done_first, time.time() - t_first) if t_first else None
                    live.set(job.describe(prog), done=done, total=total, eta=eta)
                    note = job.note(prog)
                    if note and note != last_note:
                        last_note = note
                        live.log(note)
                    if prog.get("phase") == "finished":
                        break
                    if prog.get("phase") == "error":
                        error = "worker failed:\n" + prog.get("error", "")
                        live.log(error); break
                    done_est = est * (done - skipped) / max(1, total - skipped)
                    reserve_s = done_est / dl_rate + DOWNLOAD_SLACK_S  # time to download what is done, plus slack
                    reserve_usd = plan.spend(dph, reserve_s) + live.traffic_usd(0, done_est)
                    why = budget.must_stop(live.spent_current(), time.time(), reserve_usd, reserve_s)
                    if why:
                        stopped_by = why
                        live.log(f"Stopping the job at {done}/{total} {unit}: {why} is near. Downloading what is done.")
                        break
                if time.time() - last_change > plan.STALL_LIMIT_S:
                    where = f" at {last_key[1]} {unit}" if last_key else " before the job reported anything"
                    drop = f"progress stalled for {plan.fmt_s(plan.STALL_LIMIT_S)}{where}"
                    live.log(f"{drop}; downloading what is done, then dropping this host."); break
                if not alive and lines:
                    dead_polls += 1
                    if dead_polls >= 3:
                        tail = vast.sh(vast.on_host(ssh, f"tail -n 30 {shlex.quote(remote)}/worker.log"), check=False, timeout=60)
                        drop = "job vanished: " + (tail.strip().splitlines() or ["no log"])[-1][:200]
                        live.log(f"{drop}; downloading what is done, then dropping this host."); break
                else:
                    dead_polls = 0
                for _ in range(max(1, round(POLL_S / 0.2))):
                    live.draw(); time.sleep(0.2)
        except KeyboardInterrupt:
            stopped_by = "Ctrl+C"
            live.log(f"Ctrl+C: stopping the job and downloading the finished {unit} (Ctrl+C again destroys at once).")
        try:
            subprocess.run(vast.on_host(ssh, "pkill -f " + shlex.quote(f"[{match[0]}]{match[1:]}")), capture_output=True, timeout=60)
        except subprocess.TimeoutExpired:
            pass

        def dl_guard():  # downloading: only the hard spend cap stops it
            if budget.spent_before + live.spent_current() >= budget.cap():
                raise Stop("budget reached during the download")
        live.guard = dl_guard
        got, moved, last_err, t_dl = 0, 0, None, time.time()
        for k in range(DOWNLOAD_TRIES):
            phase("download", f"Listing finished {unit} on the server…", unit="bytes")
            try:
                rs = remote_sizes(ssh, remote, job.fetch)
                want = plan.to_download(rs, local_sizes(R.out, job.fetch))
                total_b = sum(rs[p] for p in want)
                live.set(f"Downloading {len(want)} files, {plan.fmt_bytes(total_b)}", total=total_b)

                def on_dl(nb, base=live.received):
                    live.done, live.received = nb, base + nb
                    live.phase = f"Downloading {plan.fmt_bytes(nb)}/{plan.fmt_bytes(total_b)}"
                if want:
                    got += ticking(live, lambda: download(ssh, want, remote, R.out, on_dl))
                    moved += total_b
                if not plan.to_download(rs, local_sizes(R.out, job.fetch)):
                    last_err = None; break
                last_err = "files did not arrive intact"
            except (RuntimeError, subprocess.TimeoutExpired, OSError, tarfile.TarError) as e:
                last_err = str(e).strip()[:200]
                live.log(f"Download try {k + 1} failed: {last_err}")
        if moved and time.time() > t_dl:
            R.dl_rate = moved / (time.time() - t_dl)
            run["download_mb_s"] = round(R.dl_rate / 1e6, 1)
        run[f"{unit}_downloaded"], run["bytes_downloaded"] = got, moved
        if last_err:
            raise BadHost(f"download failed {DOWNLOAD_TRIES} times: {last_err}")
        left = plan.pending(R.outputs, job.done(R.out))
        run[f"{unit}_left"] = len(left)
        if error:
            raise RuntimeError(error)
        if drop:
            raise BadHost(drop)
        return "done" if not left else (stopped_by or f"{len(left)} {unit} not done")
    except BaseException as e:
        error, caught = error or f"{type(e).__name__}: {e}", e
        raise
    finally:
        live.guard = None
        if t_phase[1]:
            phases[t_phase[1]] = round(time.time() - t_phase[0], 1)
        reason = str(caught) if isinstance(caught, BadHost) else None
        if iid:
            _ignore_signals()  # nothing may interrupt the destroy
            live.start(f"Destroying instance {iid}… (Ctrl+C is ignored until it is gone)")
            ok = vast.destroy(iid)
            live.t_end = time.time()  # the clock stops with the instance
            _catch_signals()
            if ssh:  # close the multiplexing master
                try:
                    subprocess.run(ssh[:-1] + ["-O", "exit", ssh[-1]], capture_output=True, timeout=30)
                except subprocess.TimeoutExpired:
                    pass
            cost = live.spent_current()
            run.update({"minutes": round(live.billed_s() / 60, 1), "cost_usd": round(cost, 2), "phase_seconds": phases,
                        "stopped_by": stopped_by, "dropped": reason, "error": None if reason else error, "destroyed": ok})
            budget.record(mid, cost, reason)
            live.spent_before = budget.spent_before
            live.t_bill = None
            job.attempt_ended(run, R.out)
            live.log(f"Instance {iid} {'destroyed' if ok else 'NOT DESTROYED: run  vastai destroy instance ' + str(iid)}. "
                     f"This host: {run['minutes']:.0f} min, about ${cost:.2f}; all hosts ${budget.spent_before:.2f}.")
            if not ok:
                raise RuntimeError(f"instance {iid} could not be destroyed: run  vastai destroy instance {iid}")
        else:
            budget.record(mid, 0.0, reason)
