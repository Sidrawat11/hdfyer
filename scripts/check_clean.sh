#!/usr/bin/env bash
# The repository's cleanliness check (see scripts/check_clean.py for the rules). Exit 1 on any hit.
#
#   scripts/check_clean.sh                # tracked files and file names
#   scripts/check_clean.sh --staged       # the index: the pre-commit hook (scripts/install_hooks.sh)
#   scripts/check_clean.sh --history      # plus every commit message, author, blob and file name ever (git log -p --all)
#
# The series/source/personal blocklist is built at run time from local files listed in
# ~/.config/hdfyer-check/sources.txt (or $HDFYER_CHECK_SOURCES), and/or from $HDFYER_BLOCKLIST (a CI secret). It is
# never written into the repository, and the output names only where a hit is, never the term.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
exec python3 "$here/check_clean.py" "$@"
