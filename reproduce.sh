#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
if [[ -z "${PPL_LAB:-}" && ! -d /workspace/ppl-lab ]]; then
    export PPL_LAB="$PWD/.lab"
fi
lab=$(python3 -c 'from upstream import LAB; print(LAB)')
src=$(python3 -c 'from upstream import HLE; print(HLE)')
rev=$(python3 -c 'from upstream import SHA; print(SHA)')
mkdir -p "$lab"
tmp=$(mktemp -d "$lab/replay.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
if [[ ! -d "$src" ]]; then
    git init -q --bare "$tmp/source"
    git -C "$tmp/source" fetch -q --depth=1 --no-tags \
        https://github.com/koriyoshi2041/heuristic-learning-experiments.git "$rev"
    test "$(git -C "$tmp/source" rev-parse FETCH_HEAD)" = "$rev"
    mkdir "$tmp/snapshot"
    git -C "$tmp/source" archive "$rev" | tar -xf - -C "$tmp/snapshot"
    mv -T "$tmp/snapshot" "$src"
fi
(cd "$src" && python3 -B history/verify.py && python3 -B extensions/activecache/check.py)
python3 -B -m unittest -v
python3 -B generate.py --workers "${WORKERS:-3}"
python3 -B evaluate.py > "$tmp/stream.json"
python3 -B active.py > "$tmp/active.json"
python3 - "$tmp" <<'PY'
import json
import sys
from pathlib import Path

for name in ("stream.json", "active.json"):
    saved = json.loads((Path("results") / name).read_text())
    new = json.loads((Path(sys.argv[1]) / name).read_text())
    if new != saved:
        raise SystemExit(f"{name} differs from the reference output")
    print(name, "reproduced")
PY
