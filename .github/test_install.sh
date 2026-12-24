#!/usr/bin/env bash
set -euo pipefail

root="$PWD"
shopt -s nullglob
files=("$root"/dist/*."$1")
[[ ${#files[@]} == 1 ]] || { echo "Expected one .$1 distribution"; exit 1; }
extra=${2:-}
cd "$(mktemp -d)"
python -m venv env
py=env/bin/python
if [[ "$RUNNER_OS" == Windows ]]; then py=env/Scripts/python.exe; fi
"$py" -m pip install --no-cache-dir "${files[0]}$extra"
"$py" -m pip check
"$py" -I "$root/.github/check_install.py" "$extra"
