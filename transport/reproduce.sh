#!/bin/sh
set -eu
if [ "$#" -ne 3 ]; then echo 'usage: sh reproduce.sh BASE_CHECKOUT PR_CHECKOUT WORK_DIRECTORY' >&2; exit 2; fi
HERE=$(CDPATH='' cd "$(dirname "$0")" && pwd)
BASE=$(CDPATH='' cd "$1" && pwd)
PR=$(CDPATH='' cd "$2" && pwd)
mkdir -p "$3"; WORK=$(CDPATH='' cd "$3" && pwd)
[ "$(git -C "$BASE" rev-parse HEAD)" = 096b24900e109fb52916e4c7f12ae41dc3913dc0 ]
[ "$(git -C "$PR" rev-parse HEAD)" = 120199551ba869237ee856d6a4d015f7a67630a7 ]
P=${PYTHON:-python}
if [ ! -f "$WORK/test.jsonl" ]; then
    curl -fsSL --retry 3 https://huggingface.co/datasets/lmms-lab-eval/egotempo/resolve/218588aacb3e2a7fe72e0dba0d455352b283166e/test.jsonl -o "$WORK/test.jsonl"
fi
if [ ! -f "$WORK/original.json" ]; then
    curl -fsSL --retry 3 https://raw.githubusercontent.com/google-research-datasets/egotempo/7022ba77b4d89f51cf34e499767995ccd5c90c7a/egotempo_openQA.json -o "$WORK/original.json"
fi
"$P" - "$WORK" <<'PY'
from pathlib import Path
import hashlib, sys
work = Path(sys.argv[1])
assert hashlib.sha256((work/'test.jsonl').read_bytes()).hexdigest() == 'ab2aaa82292cb95749e0920cdf9e426a6b0929abc642899b120460030026b6d0'
assert hashlib.sha256((work/'original.json').read_bytes()).hexdigest() == 'adc9e7d5b1075a46e2648d4e34260b41d26b8c6e339159b3746a3fe7fdf94eaf'
PY
export HF_HOME="$WORK/hf" HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
PYTHONPATH="$BASE${PYTHONPATH:+:$PYTHONPATH}" "$P" "$HERE/replay.py" "$WORK/test.jsonl" "$WORK/original.json" "$WORK/media" sent "$WORK/baseline.json"
PYTHONPATH="$PR${PYTHONPATH:+:$PYTHONPATH}" "$P" "$HERE/replay.py" "$WORK/test.jsonl" "$WORK/original.json" "$WORK/media" rejected "$WORK/patched.json"
PYTHONPATH="$PR${PYTHONPATH:+:$PYTHONPATH}" "$P" "$HERE/native_collision_bound.py" "$WORK/test.jsonl" "$WORK/baseline.json" "$WORK/anls-bound.json"
