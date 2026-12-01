#!/bin/sh
set -eu
if [ "$#" -ne 2 ]; then
    echo 'usage: sh rebuild.sh LMMS_EVAL_CHECKOUT WORK_DIRECTORY' >&2
    exit 2
fi
KIT=$(CDPATH='' cd "$(dirname "$0")" && pwd)
REPO=$(CDPATH='' cd "$1" && pwd)
mkdir -p "$2"
WORK=$(CDPATH='' cd "$2" && pwd)
[ "$(git -C "$REPO" rev-parse HEAD)" = 120199551ba869237ee856d6a4d015f7a67630a7 ] || { echo "Use the PR revision documented in README.md" >&2; exit 1; }
C="$WORK/charades"; S="$WORK/star"; O="$WORK/receipts"; I="$WORK/annotations"
mkdir -p "$C" "$S" "$O/native" "$I"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 FORCE_QWENVL_VIDEO_READER=decord
export HF_HOME="$WORK/hf" HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
P=${PYTHON:-python}
fetch() {
    if [ ! -f "$2" ]; then
        curl --fail --location --retry 3 "$1" --output "$2.part"
        mv "$2.part" "$2"
    fi
}
fetch https://huggingface.co/datasets/lmms-eval/charades_sta/resolve/799008a8e37860e3bbd8418c6e3111b0bc05f648/data/test-00000-of-00001.parquet "$I/charades.parquet"
fetch https://star-benchmark.s3.us-east.cloud-object-storage.appdomain.cloud/Question_Answer_SituationGraph/STAR_val.json "$I/STAR_val.json"
"$P" "$KIT/selection.py" "$I/charades.parquet" "$C" "$REPO" "$O/manifest.json"
"$P" "$KIT/fetch_media.py" "$O/manifest.json" "$C" "$O/media.json"
"$P" "$KIT/native/prepare_star.py" --annotations "$I/STAR_val.json" --repo "$REPO" --work "$S" --evidence "$O/native" --archive-cache "$C/archives"
"$P" "$KIT/native/stage_option_control.py" "$O/native/manifest.json" "$S" "$O/native/option-order-control.json"
"$P" "$KIT/trace_frames.py" "$C" "$O/frame-trace.json"
"$P" "$KIT/trace_frames.py" "$S" "$O/native/frame-trace.json" --prefix star_paired --full-arm full
"$P" "$KIT/reference_images.py" "$O/frame-trace.json" "$C/videos" "$O/source-images.json"
"$P" "$KIT/reference_images.py" "$O/native/frame-trace.json" "$S/videos" "$O/native/source-images.json"
"$P" "$KIT/native/extend_option_oracle.py" "$O/native/source-images.json" "$S/star_option_order_bounded.jsonl" "$O/native/source-images-with-order-control.json"
"$P" "$KIT/gpu/build_inputs.py" --evidence "$O" --charades "$C" --star "$S" --destination "$WORK/payload" --receipt "$O/inputs.json"
"$P" "$KIT/verify.py" "$WORK"
