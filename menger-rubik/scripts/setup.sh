#!/usr/bin/env bash
# Create the virtualenv used by play.sh.  System numpy/Pillow are reused.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --upgrade pip >/dev/null
.venv/bin/pip install -r requirements.txt
echo "ready: run ./play.sh"
