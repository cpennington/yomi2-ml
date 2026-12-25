#!/bin/bash
# The speed test and the exploiter jobs on a Mac: run in the folder python/mac_package.py made (docs/mac.md). Keep it plugged in, lid open.
#   bash run.sh                      the speed test, first (about ten minutes; --quick: only whether it runs)
#   bash run.sh train --hours 8      the jobs in jobs/; carries on where it stopped; finished ones are in results/
#   bash run.sh send                 copies results the connected shared folder does not have yet (the two above do it when they finish)
# First run: makes a Python environment in this folder and downloads PyTorch and NumPy into it. Everything stays in this folder.
set -e
cd "$(dirname "$0")"
[ "$(uname -sm)" = "Darwin arm64" ] || { echo "this package is for a Mac with an Apple chip"; exit 1; }
if [ ! -x .venv/bin/python ]; then
  if command -v uv >/dev/null; then uv venv --python 3.12 .venv
  else
    PY=; for p in python3.13 python3.12 python3.11 python3; do
      command -v $p >/dev/null && $p -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null && { PY=$p; break; }; done
    [ -n "$PY" ] || { echo "needs Python 3.11 or newer (python.org), or uv"; exit 1; }
    $PY -m venv .venv
  fi
fi
if ! .venv/bin/python -c 'import torch, numpy' 2>/dev/null; then
  if command -v uv >/dev/null; then uv pip install --python .venv/bin/python -r requirements.txt
  else .venv/bin/python -m pip install -r requirements.txt; fi
fi
# The engine was built on Windows, which neither marks it executable nor signs it; macOS runs neither.
EXE=$PWD/bin/Yomi.Headless
chmod +x "$EXE"
if ! codesign --verify "$EXE" 2>/dev/null; then codesign --force --sign - "$EXE"; fi
export YOMI_ROOT=$PWD YOMI_EXE=$EXE
# caffeinate: the Mac does not go to sleep by itself while this runs
if [ "$1" = send ]; then exec .venv/bin/python python/mac_share.py; fi
if [ "$1" = train ]; then shift; exec caffeinate -i .venv/bin/python python/mac_run.py "$@"; fi
exec caffeinate -i .venv/bin/python python/speedtest.py --net nets/net.pt --refs refs --out "speedtest-$(date +%Y%m%d-%H%M%S).json" "$@"
