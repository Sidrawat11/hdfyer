# vastrun

Rent a Vast.ai GPU, run one job on it, bring the results home, and always destroy it.

vastrun is the cloud tooling HDFyer's training jobs use (training/cloud/). A project describes its job
in a small class. vastrun handles everything else:

- picking and renting a host, and rotating away from bad ones
- spend, time and deadline caps across every host of the job
- uploading, installing packages and starting the job detached
- following the job's progress, downloading the results and resuming
- a live terminal view, plus `status.log` / `status.json`
- destroying the instance however the run ends

This README is the playbook: how to write a job, the rules the runner follows, and every trap found so far and why.

## Setup

```bash
pip install -e tools/vastrun             # into the training venv; pulls in the vastai CLI
vastai set api-key <key>                 # once per machine; the key lives in vastai's own config
vastai create ssh-key "$(cat ~/.ssh/id_ed25519.pub)"   # once per account; the private key stays in ~/.ssh
```

Nothing secret lives in this repo. The skip list lives at `~/.config/vastrun/skip_machines.json`, outside every repo.

Tests: `python -m tests.run_all` (about 10 s, no network, no GPU, no money).

## Writing a job

A job declares six things. Required: `name`, `outputs()`, `uploads(todo)` and `command(python, todo)`. The other two
have defaults: `packages` (none) and `fetch` (everything under `out/`). This is `examples/checksums/job.py`; a test
runs it end to end on the stand-in.

```python
class Checksums(vastrun.Job):
    name, unit, fetch = "checksums", "files", ("*.sha",)   # instance label, what outputs count, what to download
    packages = ()                                          # pip --no-deps names; torch and CUDA re-checked after
    def __init__(self, inputs): self.inputs = {os.path.basename(p) + ".sha": p for p in inputs}
    def outputs(self):                                     # every output; resume = those not already in --out
        return sorted(self.inputs)
    def uploads(self, todo):                               # {path on the host: local path}
        todo_file = os.path.join(tempfile.mkdtemp(), "todo.json")
        with open(todo_file, "w") as f: json.dump(todo, f)
        return {"worker.py": os.path.join(HERE, "worker.py"), "todo.json": todo_file,
                **{f"in/{o[:-4]}": self.inputs[o] for o in todo}}
    def command(self, python, todo):                       # runs in remote_dir with the image's torch Python
        return f"PYTHONUNBUFFERED=1 {python} {self.remote_dir}/worker.py > worker.log 2>&1"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); vastrun.add_arguments(ap, gpus="RTX_4090", max_usd=2); ap.add_argument("inputs", nargs="+")
    a = ap.parse_args()
    sys.exit(vastrun.run(Checksums(a.inputs), a, out=a.out or "out/checksums"))
```

**The remote side** (`examples/checksums/worker.py`) must:

- Write its outputs under `out/`, each to a temp name (`x.tmp`, `x.tmp.png`) and `os.replace` it when complete.
  Temp and `.part` names are never counted as done and never downloaded.
- Keep `progress.json` in its working directory up to date: `{"phase": str, "done": int, "total": int}`, with an
  optional `"skipped"`. Write it atomically (temp file, then `os.replace`), or the poller reads half a JSON.
- Write `progress.json` as soon as it starts.
- Set `"phase": "finished"` at the end, or `"phase": "error"` with `"error": traceback`.
- Skip outputs it already has.
- Be recognisable by `pgrep -f`. By default the runner looks for the first `*.py` word of the command, as written;
  set `Job.process` otherwise.

Optional hooks:

| hook | when the runner calls it |
|---|---|
| `estimate_bytes(todo)` | sizing the instance disk and the reserve kept for downloading |
| `preflight(todo, out)` | before renting and before a dry run's plan line, e.g. a local size estimate or disk check; `sys.exit` to refuse |
| `describe(progress)` | live-view text for the work phase |
| `note(progress)` | a one-off log line when it returns something new |
| `attempt_ended(run, out)` | after each host is destroyed, with that attempt's record (e.g. to write a manifest) |

Attributes with defaults: `unit` (`"items"`), `remote_dir` (`/workspace/job`), `process`, `work_phase`, and
`offer_filters` (the Vast query terms beyond GPU, price and disk).

The runner always provides these flags: `--smoke --out --gpus --max-dph --max-usd --max-hours --deadline --geo`,
`--skip-machine --skip-geo --auto --max-attempts --min-upload-mbps --image --dry-run --yes`. A job adds its own
flags to the same parser. `training/cloud/qat_job.py` in this repository is a full real example: it adds its own
flags, a preflight check, live text and the files to fetch.

To test a job without renting anything, use `vastrun.testing.StandIn`. It puts stand-in `vastai` and `ssh` first on
PATH. Each fake host behaves as told: ok, still loading, slow upload, slow download, or stalled. Every remote command
runs locally in bash. See `tests/test_runner.py`. Name the script by `{self.remote_dir}/…` in `command()`, as the example does; trap 13 explains why.

## What a run does

1. **Plan.** Outputs minus what is already in `--out` is the todo. If nothing is left: "Nothing to do." Then the
   preflight, and with `--dry-run` the plan line (upload size, disk, caps), then stop.
2. **Offer.** The cheapest offer for each GPU type in `--gpus` order, under `--max-dph`, with enough disk.
   Machines on the skip list and locations matching `--skip-geo` are left out.
3. **Attempt** (one host), in this order:
   - rent, then wait for "running"
   - wait for ssh
   - find the torch interpreter
   - upload (one tar stream)
   - install the job's packages
   - start the command detached
   - poll `progress.json` every 5 s
   - stop the job, download what is done, destroy the host
4. **Rotate** (`--auto`). If the host turned out bad, destroy it, add it to the skip list and rent the next offer, up
   to `--max-attempts`. Without `--auto` the run stops and suggests `--auto`.
5. **End.** The last line of the terminal, `status.log` and `status.json` (`final`) is `DONE …` or `FAILED (why) …`,
   with how many outputs arrived and what each host cost. Exit status 0 only when everything is downloaded.

### Host rules (when a host is "bad")

| rule | limit | why |
|---|---|---|
| still loading | 6 min after renting | some hosts sit in "loading" (image pull) indefinitely while billing |
| ssh not up | 3 min after "running" | a host can be "running" with sshd never reachable |
| slow upload | under `--min-upload-mbps` (50) over the first 30 s | the upload would eat the budget; judged early, before much is spent |
| stalled | `progress.json` unchanged for 3 min | the job hung (driver, OOM, deadlock); what is done is downloaded first |
| job vanished | the process is gone 3 polls in a row without "finished" | crashed; its log's last line is the reason |
| probe, pip or launch timed out | per call | the host is too slow or broken to trust |
| download failed 3 times | per attempt | the link is broken |

A bad host goes on the **global skip list** (`~/.config/vastrun/skip_machines.json`; `$VASTRUN_SKIP_FILE` overrides)
with its reason, date, project, location, GPU and price. Every project reads that list, so a host one project found
bad is never rented by another. `python -m vastrun skips` shows the list. `skips add ID REASON`, `skips remove ID` and
`skips import OLD.json` edit it; `import` takes an old per-project file.

`--skip-geo` defaults to New Mexico. Three New Mexico hosts in a row were abandoned by hand during the teacher runs of
2026-10-19.

### Money, time and Ctrl+C

- **One cap for all hosts.** `--max-usd` covers every attempt together, both the hourly price and per-GB traffic.
  Uploads are charged at the offer's `inet_down_cost`, downloads at `inet_up_cost`.
- **Margin.** The runner stays $0.15 under the cap, because billing runs a few seconds past its own clock while the
  destroy goes through.
- **New hosts.** A host is only rented if the budget left covers at least 12 minutes at its price.
- **Stopping work.** While the job works, the runner stops it as soon as any of these is near: spend plus the cost of
  downloading what is done (plus 2 min of slack), `--max-hours`, or `--deadline`. It then downloads what is done.
- **Deadline.** No new host is rented after `--deadline` (HH:MM, the next one coming). While setting up a host
  (nothing to download yet), any cap or the deadline ends the attempt at once.
- **First Ctrl+C** while working stops the job and downloads the finished outputs.
- **Second Ctrl+C** destroys at once.
- **During the destroy,** Ctrl+C, SIGTERM and SIGHUP are ignored until the instance is gone. A closed terminal
  (SIGHUP) or a `kill` (SIGTERM) is treated like Ctrl+C, so the instance is destroyed then too.
- **Destroy, never stop.** A stopped instance still bills for its disk. If the destroy fails after 5 tries, the run
  says so loudly with the command to run.
- **If the laptop dies** mid-run, nothing can clean up. Check https://cloud.vast.ai/instances/ or run
  `vastai show instances`, then `vastai destroy instance <id> -y`.

### Status files

`<out>/status.log` gets one line a minute, plus one on every phase change and every dropped host:
time · attempt · machine · phase · progress · speed · ETA · spent. `<out>/status.json` holds the latest state,
including `<unit>_downloaded`, `<unit>_total`, `hosts` and `last_drop`. Both are flushed and fsynced on every write,
so `tail -f` or another program can follow an unattended run.

## Known traps, and why the code is the way it is

Each one cost a real run, or showed up in the stand-in tests.

1. **PEP 668: "externally-managed-environment".** In `pytorch/pytorch:2.10.0-cuda12.8-cudnn9-runtime`, torch lives in
   the system Python, so a plain `pip install` refuses. Two teacher smoke runs (2026-10-18 and 19) died here. Fix:
   `--break-system-packages`, which is fine in a throwaway container.
2. **pip replacing torch.** Without `--no-deps`, a package's requirements can pull in another torch built for a
   different CUDA. The job then fails on the GPU, or silently runs on the CPU. Fix: `--no-deps`, every dependency
   named by the job, then a re-check that torch has the same version and CUDA is still available.
   `install_packages` raises otherwise.
3. **`python` over ssh is not the image's Python.** A non-login ssh shell can find the OS's `/usr/bin/python3` (no
   torch) first. Fix: `find_python` tries a login shell, then `/opt/conda`, `/opt/venv` and `/usr/local`, then every
   `python3` on PATH. It returns the absolute path of the first one that has torch with CUDA, and the job runs with
   that path.
4. **`a && b &` keeps ssh open.** `rm -f p && setsid bash -c '…' > /dev/null 2>&1 &` backgrounds the whole `&&` chain
   as a subshell that inherits ssh's stdout, so the ssh call blocks until the job ends. A real run (2026-10-19) timed
   out at 60 s on exactly that. Fix: `start_detached` runs the `before` step in its own ssh call. Then only
   `setsid nohup bash -c '…' > /dev/null 2>&1 < /dev/null &` sits behind the `&`. The stand-in test proves the old
   form still hangs.
5. **`pgrep -f` matching itself.** The shell running `pgrep -f teacher_worker.py` contains that text, so the job always
   looked alive. Fix: bracket the first character (`[t]eacher_worker.py`).
6. **A job that finishes before the first check.** `start_detached` looked for the process once it was launched; a
   job done within milliseconds was reported as "not running after launch". Fix: the runner deletes `progress.json`
   before launching. A `progress.json` present afterwards proves the job started.
7. **ssh waiting forever.** A password or passphrase prompt never returns in a script, and a dead host can hang the
   TCP connect. Fix: `BatchMode=yes`, `ConnectTimeout=10`, `ServerAliveInterval=30` (a connection that dies
   mid-transfer ends within about 90 s). Each `wait_ssh` attempt is killed after its own timeout, so one hung attempt
   cannot block the wait.
8. **ssh multiplexing too early.** A ControlMaster that hangs while connecting makes every later call on that socket
   hang too. Fix: multiplex (`with_control`) only after a plain `ssh true` has worked.
9. **`ssh` without `-n` eats stdin.** In a polling loop it swallows the caller's input. Fix: `on_host` adds `-n`
   (before the host) whenever no stdin is meant.
10. **Slow transfers vary by host, not by us.** Single-stream ssh downloads ran at about 3 MB/s on two hosts. The
    upload is judged in its first 30 s. The download speed measured on one host feeds the reserve the next host keeps
    for downloading. Downloads use a `.part` file and a rename, and retry up to 3 times, fetching only what is
    missing or the wrong size.
11. **Billing outlives our clock.** Destroying takes seconds, and Vast bills until it is done. Hence the $0.15 margin,
    and the clock stopping only when `destroy` returns.
12. **Half-written files.** A host lost mid-write leaves a truncated output. Outputs are renamed into place on both
    sides, so a file that exists is complete. A zero-byte file counts as missing.
13. **On the stand-in, every host is this machine.** The runner stops a job with `pkill -f <pattern>`. With a bare
    pattern like `worker.py`, that killed other tests' workers, and once the shell running the tests. With nothing
    left to rent, `--auto` then searched for offers for 10 minutes. Fix: the default pattern is the script word as
    the command writes it. A job tested on the stand-in names its script by `{self.remote_dir}/…`, which is unique
    per test. Real hosts run one job each, so a short pattern is fine there.

## Layout

| file | what |
|---|---|
| `vastrun/vast.py` | the Vast and ssh helpers: offers, rent, waits, find_python, install_packages, start_detached, destroy |
| `vastrun/runner.py` | `Job`, `add_arguments`, `run`: attempts, rotation, transfers, live view |
| `vastrun/plan.py` | pure parts: budget, deadline, bad-host limits, what to fetch, status log |
| `vastrun/skips.py` | the global skip list (`python -m vastrun skips`) |
| `vastrun/testing.py` | stand-in vastai and ssh, `DummyJob`, `StandIn` |
| `examples/checksums/` | the example job above and its worker |
| `tests/` | helpers, pure parts, the example, and the stand-in runs (full run, resume, caps, deadline, Ctrl+C once and twice, every rotation rule) |
