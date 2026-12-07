"""python -m vastrun skips [list | add ID REASON | remove ID | import FILE]: the global skip list."""
import argparse, sys

from . import skips


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m vastrun", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sk = sub.add_parser("skips", help="show or edit the global skip list")
    sk_sub = sk.add_subparsers(dest="action")
    add = sk_sub.add_parser("add"); add.add_argument("machine_id"); add.add_argument("reason"); add.add_argument("--project")
    rm = sk_sub.add_parser("remove"); rm.add_argument("machine_id")
    imp = sk_sub.add_parser("import", help="merge an old per-project skip file"); imp.add_argument("file"); imp.add_argument("--project")
    a = ap.parse_args(argv)
    if a.action == "add":
        skips.add(a.machine_id, a.reason, project=a.project)
    elif a.action == "remove":
        skips.remove(a.machine_id)
    elif a.action == "import":
        added = skips.import_file(a.file, project=a.project)
        print(f"imported {len(added)} machine(s): {', '.join(added) or '-'}")
    entries = skips.load()
    print(f"{skips.path()}: {len(entries)} machine(s)")
    for mid, e in sorted(entries.items()):
        print(f"  {mid:>8}  {e.get('date', '?'):19}  {e.get('project') or '-':16}  {e.get('geolocation') or '-':20}  {e.get('reason')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
