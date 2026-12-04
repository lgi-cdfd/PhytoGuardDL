#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
PY_BIN="${PYTHON:-python3}"

# On macOS Homebrew/Framework Python, locate OpenMP dylib bundled with scikit-learn if present
SK_DYLIB="$("$PY_BIN" -c 'import sklearn, os; p=os.path.join(os.path.dirname(sklearn.__file__), ".dylibs"); print(p if os.path.isdir(p) else "")' 2>/dev/null || true)"
if [ -n "$SK_DYLIB" ]; then
  export DYLD_LIBRARY_PATH="${SK_DYLIB}:${DYLD_LIBRARY_PATH:-}"
fi

exec "$PY_BIN" "$ROOT_DIR/webserver/server_phytoguarddl.py" --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}"
