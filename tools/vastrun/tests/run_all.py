"""Runs every test, each in its own process, several at once: the stand-in runs spend most of their time waiting on
subprocesses, so the suite takes about as long as its slowest test.

    python -m tests.run_all [-j N]
"""
import argparse, os, subprocess, sys, time, unittest
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ids(suite):
    for t in suite:
        yield from ids(t) if isinstance(t, unittest.TestSuite) else [t.id()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", type=int, default=min(16, (os.cpu_count() or 2) * 2))
    a = ap.parse_args()
    tests = sorted(ids(unittest.defaultTestLoader.discover(os.path.join(ROOT, "tests"), top_level_dir=ROOT)))
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    run = lambda t: (t, subprocess.run([sys.executable, "-W", "error::ResourceWarning", "-m", "unittest", t], cwd=ROOT,
                                       capture_output=True, text=True, env=env))
    t0 = time.time()
    with ThreadPoolExecutor(a.j) as pool:
        results = list(pool.map(run, tests))
    failed = [(t, r) for t, r in results if r.returncode != 0]
    for t, r in failed:
        print(f"FAIL {t}\n{r.stderr.strip()}\n")
    print(f"{len(tests) - len(failed)}/{len(tests)} passed in {time.time() - t0:.1f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
