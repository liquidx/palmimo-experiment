#!/usr/bin/env bash
# Run the app (main.py by default) against the 3D simulator page.
# Usage: ./sim/run.sh [script.py] [args...]
#   ./sim/run.sh --message hi --repeat 1        # runs main.py
#   ./sim/run.sh sim/walk_step.py --steps 1     # runs another script
set -euo pipefail
cd "$(dirname "$0")/.."
script=main.py
if [[ "${1:-}" == *.py ]]; then script="$1"; shift; fi
exec uv run --with websockets python sim/run.py "$script" "$@"
