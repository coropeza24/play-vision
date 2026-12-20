#!/bin/bash
# One-click setup + launch for NFL Play Vision (macOS). Double-click to run.
cd "$(dirname "$0")" || exit 1
echo "== NFL Play Vision in: $(pwd)"

PY=""
for c in python3.12 python3.11 python3; do
  if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "No python3 found. Install it with: brew install python@3.12"; read -n1 -r -p "Press any key"; exit 1; }

if [ ! -d .venv ]; then
  echo "== Creating virtual environment with $($PY --version)"
  "$PY" -m venv .venv || { echo "venv failed"; read -n1 -r -p "Press any key"; exit 1; }
fi
source .venv/bin/activate

# Only reinstall when requirements.txt changes
STAMP=".venv/.req_installed"
if [ ! -f "$STAMP" ] || ! cmp -s requirements.txt "$STAMP"; then
  echo "== Installing requirements (a few minutes the first time)"
  python -m pip install --upgrade pip -q
  pip install -r requirements.txt || { echo "pip install failed - scroll up for the error"; read -n1 -r -p "Press any key"; exit 1; }
  cp requirements.txt "$STAMP"
  echo "== Running tests"
  python -m pytest -q
fi

echo "== Starting the app at http://localhost:8501  (close this window or press Ctrl+C to stop)"
( sleep 3; open "http://localhost:8501" ) &
streamlit run app.py
