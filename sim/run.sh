#!/usr/bin/env bash
# Run the app (main.py by default) against the 3D simulator page.
# Usage: ./sim/run.sh [app args...]      e.g. ./sim/run.sh --message hi --repeat 1
set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run --with websockets python sim/run.py main.py "$@"
