"""The global skip list: Vast machines that proved bad for any project, never rented again by any of them.

~/.config/vastrun/skip_machines.json, or $VASTRUN_SKIP_FILE. {machine id: {"reason", "date", "project", ...}}.
Written atomically (temp file + rename), so two projects adding at once cannot leave half a file.
"""
import json, os, time


def path():
    return os.environ.get("VASTRUN_SKIP_FILE") or os.path.join(
        os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), "vastrun", "skip_machines.json")


def load(file=None):
    """{machine id: entry}; a missing or unreadable file is an empty list."""
    try:
        with open(file or path()) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(skips, file):
    os.makedirs(os.path.dirname(file) or ".", exist_ok=True)
    tmp = f"{file}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(skips, f, indent=1)
    os.replace(tmp, file)


def add(machine_id, reason, project=None, file=None, date=None, **info):
    """Adds (or refreshes) a machine with why and when; returns the whole list."""
    file = file or path()
    skips = load(file)
    skips[str(machine_id)] = {"reason": reason, "date": date or time.strftime("%Y-%m-%d %H:%M:%S"),
                              **({"project": project} if project else {}), **info}
    _save(skips, file)
    return skips


def remove(machine_id, file=None):
    file = file or path()
    skips = load(file)
    if skips.pop(str(machine_id), None) is not None:
        _save(skips, file)
    return skips


def import_file(src, project=None, file=None):
    """Merges an old per-project skip file ({id: {"reason", "time", ...}}) into the global list; the old "time" becomes
    "date". Entries already in the global list are kept as they are. Returns the ids added."""
    file = file or path()
    old, skips, added = load(src), load(file), []
    for mid, e in old.items():
        if str(mid) in skips:
            continue
        e = dict(e) if isinstance(e, dict) else {"reason": str(e)}
        e.setdefault("date", e.pop("time", None) or time.strftime("%Y-%m-%d %H:%M:%S"))
        e.setdefault("reason", "imported")
        if project:
            e.setdefault("project", project)
        skips[str(mid)] = e
        added.append(str(mid))
    if added:
        _save(skips, file)
    return added
