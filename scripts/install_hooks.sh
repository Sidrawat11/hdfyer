#!/usr/bin/env bash
# Installs the pre-commit hook: every commit runs scripts/check_clean.sh on the staged files first.
set -euo pipefail
root="$(git rev-parse --show-toplevel)"
cat > "$root/.git/hooks/pre-commit" <<'HOOK'
#!/usr/bin/env bash
# HDFyer: refuse any commit that adds a page image, a series or source name, or personal data.
exec "$(git rev-parse --show-toplevel)/scripts/check_clean.sh" --staged --require-blocklist
HOOK
cat > "$root/.git/hooks/commit-msg" <<'HOOK'
#!/usr/bin/env bash
# HDFyer: the commit message gets the same blocklist check as the files.
msg="$1"
HDFYER_MSG_FILE="$msg" python3 - <<'PY'
import os, sys
sys.path.insert(0, os.path.join(os.popen("git rev-parse --show-toplevel").read().strip(), "scripts"))
import check_clean as c
terms, _ = c.build_blocklist()
rep = c.Report()
c.scan_text(open(os.environ["HDFYER_MSG_FILE"], encoding="utf-8").read(), "[commit message]", c.compile_terms(terms), rep)
for where, rule in rep.hits:
    print(f"HIT  {where}  [{rule}]")
sys.exit(1 if rep.hits else 0)
PY
HOOK
chmod +x "$root/.git/hooks/pre-commit" "$root/.git/hooks/commit-msg"
echo "installed pre-commit and commit-msg hooks"
