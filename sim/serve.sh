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
# A sim-only copy of the devkit's stage: no auto-orbit, and it also hands back
# its camera, orbit controls and head-camera view so the page can fix the view.
# Regenerated on every serve, so it always tracks the devkit's own stage.
sed -e "s/^  controls.autoRotate = .*/  controls.autoRotate = false;/" \
    -e "s/^    pose,$/    camera, controls, view, pose,/" \
    src/scripts/robot-stage.js > src/scripts/robot-stage-sim.js
grep -q "camera, controls, view, pose," src/scripts/robot-stage-sim.js \
  || { echo "serve.sh: could not patch robot-stage.js (devkit changed?)" >&2; exit 1; }
exec npm run dev -- --host 127.0.0.1
