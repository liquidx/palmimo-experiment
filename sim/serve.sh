#!/usr/bin/env bash
# Serve the 3D simulator page at http://localhost:4321/sim/ from a local
# palmimo-devkit checkout (default: ../palmimo-devkit next to this repo).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
devkit="${PALMIMO_DEVKIT:-$here/../../palmimo-devkit}"
if [ ! -d "$devkit/docs-site" ]; then
  git clone --depth 1 https://github.com/Jizai-inc/palmimo-devkit.git "$devkit"
fi
cd "$devkit/docs-site"
[ -d node_modules ] || npm install --no-audit --no-fund
mkdir -p src/pages
cp "$here/sim.astro" src/pages/sim.astro
exec npm run dev -- --host 127.0.0.1
