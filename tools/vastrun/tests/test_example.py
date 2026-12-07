"""The README's example job (examples/checksums) runs end to end on the stand-in and gets the checksums right."""
import hashlib, os, sys, tempfile, unittest
from pathlib import Path

from vastrun.testing import StandIn, offer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples" / "checksums"))
from job import Checksums  # noqa: E402


class Example(unittest.TestCase):
    def test_checksums_job(self):
        with tempfile.TemporaryDirectory() as t, StandIn(t) as s:
            files = []
            for k in range(3):
                f = Path(t) / f"f{k}.bin"; f.write_bytes(os.urandom(1000 + k)); files.append(str(f))
            r = s.run(Checksums(files), [offer(1, 11)], {11: "ok"})
            self.assertEqual(r["code"], 0, r["out"])
            self.assertEqual(r["destroys"], 1)
            got = {n: (Path(t) / "out" / n).read_text().strip() for n in r["files"]}
            self.assertEqual(got, {os.path.basename(f) + ".sha": hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files})


if __name__ == "__main__":
    unittest.main()
