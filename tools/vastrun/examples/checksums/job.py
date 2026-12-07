"""Example job: SHA-256 of local files, computed on a rented host.  python job.py --dry-run a.bin b.bin"""
import argparse, json, os, sys, tempfile, vastrun

HERE = os.path.dirname(os.path.abspath(__file__))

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
