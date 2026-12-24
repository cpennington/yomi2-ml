#!/bin/bash
# The speed test on a Mac: run in the folder python/mac_package.py made (docs/mac.md). Keep it plugged in, lid open.
#   bash run.sh [--quick]            (more options: python/speedtest.py)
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
if ! codesign --verify "$EXE" 2>/dev/null; then chmod +x "$EXE"; codesign --force --sign - "$EXE"; fi
export YOMI_ROOT=$PWD YOMI_EXE=$EXE
# caffeinate: the Mac does not go to sleep while the test runs
exec caffeinate -i .venv/bin/python python/speedtest.py --net nets/net.pt --refs refs --out "speedtest-$(date +%Y%m%d-%H%M%S).json" "$@"
