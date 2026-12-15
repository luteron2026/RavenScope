#!/usr/bin/env bash
# Assemble the static GitHub Pages demo into a folder (default: _site).
# The page runs the Python modules below in the browser with Pyodide.
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-_site}"
rm -rf "$out"
mkdir -p "$out/py/ravenscope"
cp -r web/. "$out/"
cp ravenscope/__init__.py ravenscope/room.py ravenscope/simulator.py \
   ravenscope/processing.py ravenscope/browser.py "$out/py/ravenscope/"
cp config/room.json "$out/py/room.json"
touch "$out/.nojekyll"
echo "built $out"
