"""The repository's cleanliness check. Fails (exit 1) on any hit; prints only WHERE a hit is and which rule matched,
never the matched blocklist term itself, so its output is safe to paste anywhere.

What it checks, in every tracked file (text and binary), every tracked file NAME, and (with --history) every blob,
file name and commit message in the whole git history, plus every commit's author and committer:

  1. blocklist   series titles, source / site / group names and personal strings, built at RUN TIME from local files
                 that are never committed: the paths listed in $HDFYER_CHECK_SOURCES (default
                 ~/.config/hdfyer-check/sources.txt), and/or the newline-separated $HDFYER_BLOCKLIST (CI: a secret).
                 Supported sources: *.json key files (string values of "series"/"title"/"name"/"series_hash"),
                 *.txt (one term per line), a reader's SQLite database (series titles, source names, group names,
                 extension store names and hosts), and dir:<folder> (its child folder names).
  2. vocabulary  generic words about where pages come from (group translations, reader add-ons that fetch pages,
                 online sources) and the old project name; stored as patterns, never as names.
  3. personal    personal paths (/home/<user>, /mnt/<drive>/, C:\\Users\\<user>, /Users/<user>), e-mail addresses other
                 than no-reply ones, private keys, API tokens, IP addresses with a port, Android serials.
  4. images      image files anywhere except results/charts/*.png; PNG text/EXIF chunks and JPEG EXIF/XMP anywhere.
  5. identity    (--history) every author/committer must be the configured public identity (--identity).

    python3 scripts/check_clean.py                 # tracked files of the working tree
    python3 scripts/check_clean.py --staged        # the index (pre-commit hook)
    python3 scripts/check_clean.py --history       # all of history: git log -p --all, every blob, every message
"""
import argparse
import ipaddress
import json
import os
import re
import sqlite3
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCES = Path.home() / ".config" / "hdfyer-check" / "sources.txt"
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".avif", ".jxl", ".heic")
ARCHIVE_EXT = (".cbz", ".cbr", ".cb7", ".zip", ".rar", ".7z", ".tar", ".tachibk")
ALLOWED_IMAGES = re.compile(r"^(results/charts/[a-z0-9_]+\.png|demo/figures/[a-z0-9_]+\.webp|demo/hdfyer_demo\.gif|demo-app/app/src/main/res/drawable/[a-z0-9_]+\.xml)$")
MIN_TERM = 4
# blocklist terms that are ordinary words or code identifiers: a series or source called this is caught by the
# vocabulary and image rules instead. Kept short and generic on purpose.
COMMON = {"local source", "local", "source", "test", "hdfyer test", "none", "null", "other", "unknown",
          # ordinary words that are also some title or source name in a local library database of thousands of rows;
          # on their own they identify nothing, and this repository uses them in their ordinary sense
          "pool", "progress", "webtoon", "webtoons", "comic", "comics", "group", "rent", "resume", "github", "the run",
          "delta", "together", "alpha", "abandon", "room", "recycle", "official", "stuck", "balance", "relax",
          "github.com", "artwork", "two sides"}

# 2. vocabulary (case-insensitive). Generic words only: no site, group or series name is stored in this file.
VOCAB = [
    (r"scan\W?lat", "page origin"),
    (r"\bmanh[wu]a\b", "wording: say comic or webtoon"),
    (r"\bman[w]ha\b", "old project name"),
    (r"\btachiyomi[ .-]?extensions?\b", "extension repository"),
    (r"\b(reader|mihon|tachiyomi)['’]?s? extensions?\b|\bextensions? (repo|store|list|source)s?\b|\bsource extensions?\b",
     "reading through extensions"),
    (r"\bextensions? (is|are|was|were) (no longer )?installed\b|\binstall(ed|ing)? (an |the )?extensions?\b", "reading through extensions"),
    (r"\bonline (reading|chapter|source)s?\b|\bread(ing)? online\b|\bHttpPageLoader\b|\bHttpSource\b", "reading online through sources"),
    (r"\bcloud\s?fl[a]re\b|\bcapt[c]ha\b", "site access"),
]
# 3. personal data and secrets
PERSONAL = [
    (r"/home/(?!runner\b|user\b|<)[a-z_][a-z0-9_-]*", "personal path /home/..."),
    (r"/mnt/[a-z]/", "personal path /mnt/<drive>/"),
    (r"[A-Za-z]:\\+Users\\+(?!<)", "personal path C:\\Users\\..."),
    (r"/Users/(?!<|Shared\b)[A-Za-z]", "personal path /Users/..."),
    (r"/mnt/c/Users/", "personal path"),
    (r"-----BEGIN [A-Z ]*PRIVATE KEY-----", "private key"),
    (r"\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{40,}", "GitHub token"),
    (r"\bAKIA[0-9A-Z]{16}\b", "AWS key"),
    (r"\bsk-[A-Za-z0-9_-]{20,}", "API key"),
    (r"\bxox[abpr]-[A-Za-z0-9-]{10,}", "Slack token"),
    (r"(?i)\b(api[_-]?key|secret|token|password)\b\s*[:=]\s*['\"][A-Za-z0-9_\-/+=]{12,}['\"]", "credential assignment"),
    (r"\b(?:\d{1,3}\.){3}\d{1,3}:\d{2,5}\b", "IP address with port (adb over Wi-Fi?)"),
    (r"\bR[0-9][A-Z0-9]{9}\b", "Samsung device serial"),
    (r"ro\.serial[n]o|ANDROID_SERIAL=[A-Za-z0-9]", "device serial"),
]
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
EMAIL_OK = re.compile(r"(@users\.noreply\.github\.com|^noreply@anthropic\.com|@example\.(com|org)|@h$)", re.I)
PRIVATE_NET = re.compile(r"\b(?:10|127|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?:\.\d{1,3})?\b")


# ---------------------------------------------------------------- blocklist
def terms_from_json(path: Path) -> set[str]:
    out = set()

    def walk(x, key=None):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, k)
        elif isinstance(x, list):
            for v in x:
                walk(v, key)
        elif isinstance(x, str) and key in ("series", "title", "name", "series_hash", "remote_title"):
            out.add(x)
    walk(json.loads(path.read_text(encoding="utf-8")))
    return out


def terms_from_db(path: Path) -> set[str]:
    out = set()
    con = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)   # read only: never touches the file
    tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}

    def q(sql):
        try:
            return [r[0] for r in con.execute(sql) if r[0]]
        except sqlite3.Error:
            return []
    if "manga" in tables:
        out |= set(q("select remote_title from manga"))
    if "source" in tables:
        out |= set(q("select name from source"))
    if "chapter" in tables:
        col = "remote_" + "scan" + "lator"           # the reader's column for the group credited on a chapter
        for s in q(f"select distinct {col} from chapter"):
            out |= {p.strip() for p in re.split(r"[&,]", s)}
    if "extension_store" in tables:
        out |= set(q("select name from extension_store")) | set(q("select badge_label from extension_store"))
        for u in q("select index_url from extension_store") + q("select contact_website from extension_store"):
            host = urlparse(u).hostname or ""
            out |= {host, host.split(".")[-2] if host.count(".") >= 1 else host}
    con.close()
    return out


def build_blocklist() -> tuple[list[str], list[str]]:
    """(terms, notes): the blocklist and which sources fed it (counts only)."""
    terms, notes = set(), []
    env = os.environ.get("HDFYER_BLOCKLIST", "")
    if env.strip():
        got = {t.strip() for t in env.splitlines() if t.strip() and not t.startswith("#")}
        terms |= got
        notes.append(f"$HDFYER_BLOCKLIST: {len(got)} terms")
    src_file = Path(os.environ.get("HDFYER_CHECK_SOURCES", DEFAULT_SOURCES))
    if src_file.exists():
        for line in src_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("dir:"):
                d = Path(line[4:])
                got = {p.name for p in d.iterdir()} if d.is_dir() else set()
            else:
                p = Path(line)
                if not p.exists():
                    notes.append(f"missing source (skipped): {p.name}")
                    continue
                if p.suffix == ".json":
                    got = terms_from_json(p)
                elif p.suffix == ".db":
                    got = terms_from_db(p)
                else:
                    got = {t.strip() for t in p.read_text(encoding="utf-8").splitlines() if t.strip() and not t.startswith("#")}
            terms |= got
            notes.append(f"{Path(line[4:] if line.startswith('dir:') else line).name}: {len(got)} terms")
    clean = sorted({t.strip() for t in terms if len(t.strip()) >= MIN_TERM and not t.strip().isdigit()
                    and t.strip().lower() not in COMMON}, key=lambda t: (-len(t), t))
    return clean, notes


def compile_terms(terms: list[str]) -> list[re.Pattern]:
    """One case-insensitive pattern per chunk of terms; a term matches only as a whole word sequence."""
    pats, chunk = [], 400
    for i in range(0, len(terms), chunk):
        alts = "|".join(re.escape(t) for t in terms[i:i + chunk])
        pats.append(re.compile(rf"(?<![A-Za-z0-9])(?:{alts})(?![A-Za-z0-9])", re.I))
    return pats


# ---------------------------------------------------------------- scanning
class Report:
    def __init__(self):
        self.hits = []

    def add(self, where: str, rule: str):
        self.hits.append((where, rule))


SELF = "scripts/check_clean.py"     # holds the vocabulary and personal patterns themselves: checked for blocklist terms only
KOTLIN_LABEL = re.compile(r"^(this|super|return|break|continue)@")


def scan_text(text: str, where: str, term_pats, rep: Report, check_terms=True, rules=True):
    lines = text.splitlines()
    for n, line in enumerate(lines, 1):
        loc = f"{where}:{n}"
        if check_terms:
            for p in term_pats:
                if p.search(line):
                    rep.add(loc, "blocklist (series / source / personal term)")
                    break
        if not rules:
            continue
        for pat, rule in VOCAB:
            if re.search(pat, line, re.I):
                rep.add(loc, f"vocabulary: {rule}")
        for pat, rule in PERSONAL:
            if re.search(pat, line):
                rep.add(loc, rule)
        for m in EMAIL.finditer(line):
            if not EMAIL_OK.search(m.group(0)) and not KOTLIN_LABEL.match(m.group(0)):
                rep.add(loc, "e-mail address")
        for m in PRIVATE_NET.finditer(line):
            try:
                ip = ipaddress.ip_address(m.group(0))
            except ValueError:
                continue
            if ip.is_private and not ip.is_loopback:
                rep.add(loc, "private IP address")


def png_meta(data: bytes) -> list[str]:
    bad, i = [], 8
    while i + 8 <= len(data):
        n = int.from_bytes(data[i:i + 4], "big")
        t = data[i + 4:i + 8].decode("latin-1")
        if t in ("tEXt", "iTXt", "zTXt", "eXIf", "tIME", "iCCP"):
            bad.append(t)
        if t == "IEND":
            break
        i += 12 + n
    return bad


def scan_blob(data: bytes, name: str, where: str, term_pats, rep: Report):
    low = name.lower()
    if low.endswith(IMAGE_EXT) and not ALLOWED_IMAGES.match(name):
        rep.add(where, "image file outside results/charts/")
    if low.endswith(ARCHIVE_EXT):
        rep.add(where, "archive (chapter or backup?) file")
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        meta = png_meta(data)
        if meta:
            rep.add(where, f"PNG metadata chunks: {','.join(meta)}")
    if data[:3] == b"\xff\xd8\xff" and (b"Exif" in data[:65536] or b"http://ns.adobe.com/xap" in data[:65536]):
        rep.add(where, "JPEG EXIF/XMP metadata")
    text = data.decode("utf-8", errors="replace") if b"\x00" not in data[:8000] else data.decode("latin-1")
    scan_text(text, where, term_pats, rep, rules=name != SELF)


def git(*args) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True).stdout


def scan_tree(term_pats, rep: Report, staged: bool):
    names = git("ls-files", "-z", *(["--cached"] if staged else [])).decode().split("\0")
    for name in filter(None, names):
        scan_text(name, f"[file name] {name}", term_pats, rep)
        try:
            data = git("show", f":{name}") if staged else (ROOT / name).read_bytes()
        except (subprocess.CalledProcessError, FileNotFoundError):
            continue
        scan_blob(data, name, name, term_pats, rep)
    return len([n for n in names if n])


def scan_history(term_pats, rep: Report, identity: str | None):
    commits = git("rev-list", "--all").decode().split()
    for c in commits:
        msg = git("log", "-1", "--format=%B", c).decode("utf-8", "replace")
        scan_text(msg, f"[commit message {c[:9]}]", term_pats, rep)
        who = git("log", "-1", "--format=%an <%ae>%n%cn <%ce>", c).decode().splitlines()
        for w in who:
            if identity and w.strip() != identity:
                rep.add(f"[commit {c[:9]}]", "author/committer is not the public identity")
            for p in term_pats:
                if p.search(w.split("<")[0]):
                    rep.add(f"[commit {c[:9]}]", "blocklist term in author name")
    # the full patch text of all history (binary files are scanned below, blob by blob); the checker's own diff is
    # checked for blocklist terms only, as in the tree
    patch = git("log", "-p", "--all", "--format=commit %H", "--", ".", f":(exclude){SELF}").decode("utf-8", "replace")
    scan_text(patch, "[git log -p --all]", term_pats, rep)
    own = git("log", "-p", "--all", "--format=commit %H", "--", SELF).decode("utf-8", "replace")
    scan_text(own, f"[git log -p --all -- {SELF}]", term_pats, rep, rules=False)
    seen = set()
    for line in git("rev-list", "--all", "--objects").decode().splitlines():
        parts = line.split(" ", 1)
        if len(parts) != 2 or parts[0] in seen:
            continue
        sha, name = parts
        seen.add(sha)
        if git("cat-file", "-t", sha).strip() != b"blob":
            continue
        scan_text(name, f"[history file name] {name}", term_pats, rep)
        scan_blob(git("cat-file", "blob", sha), name, f"[history blob {sha[:9]}] {name}", term_pats, rep)
    return len(commits), len(seen)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--staged", action="store_true", help="scan the index instead of the working tree")
    ap.add_argument("--history", action="store_true", help="also scan the whole git history")
    ap.add_argument("--identity", default=os.environ.get("HDFYER_IDENTITY"),
                    help='with --history: the only allowed "Name <email>" for authors and committers')
    ap.add_argument("--require-blocklist", action="store_true", help="fail if no blocklist terms could be built")
    a = ap.parse_args()
    terms, notes = build_blocklist()
    print(f"blocklist: {len(terms)} terms built at run time from local sources (not stored in the repository)")
    for n in notes:
        print(f"  {n}")
    if not terms:
        print("  no blocklist sources: series/source names NOT checked (vocabulary, personal and image rules still run)")
        if a.require_blocklist:
            return 1
    pats = compile_terms(terms)
    rep = Report()
    n_files = scan_tree(pats, rep, a.staged)
    print(f"{'index' if a.staged else 'working tree'}: {n_files} tracked files scanned (contents and names)")
    if a.history:
        n_commits, n_objects = scan_history(pats, rep, a.identity)
        print(f"history: {n_commits} commits (messages, authors, git log -p --all) and {n_objects} objects scanned")
    seen = set()
    for where, rule in rep.hits:
        if (where, rule) not in seen:
            seen.add((where, rule))
            print(f"HIT  {where}  [{rule}]")
    print(f"\n{len(seen)} hits")
    return 1 if seen else 0


if __name__ == "__main__":
    sys.exit(main())
