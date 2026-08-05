#!/bin/bash
# Serve the Ask-E rebuttal viewer locally.
#   ./serve.sh [port]     (default 8000)
cd "$(dirname "${BASH_SOURCE[0]}")"
PORT=${1:-8000}
echo "Serving at http://localhost:$PORT  (index.html = dashboard, rebuttal.html = answer keys)"
python3 -m http.server "$PORT"
