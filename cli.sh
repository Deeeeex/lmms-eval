#!/bin/sh
set -eu
if [ "$#" -ne 2 ]; then echo 'usage: sh cli.sh LMMS_EVAL_CHECKOUT WORK_DIRECTORY' >&2; exit 2; fi
KIT=$(CDPATH='' cd "$(dirname "$0")" && pwd)
REPO=$(CDPATH='' cd "$1" && pwd)
WORK=$(CDPATH='' cd "$2" && pwd)
: "${MODEL:?Set MODEL to the exact ID served by your local OpenAI-compatible service}"
: "${BASE_URL:=http://127.0.0.1:8000/v1}"
P=${PYTHON:-python}
export HF_HOME="$WORK/hf" HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
for panel in charades star; do
    case "$panel" in
        charades) tasks=charades_paired_bounded,charades_paired_full_unique ;;
        star) tasks=star_paired_bounded,star_paired_full,star_option_order_bounded ;;
    esac
    EGOTEMPO_VIDEO_DIR="$WORK/$panel/videos" "$P" -m lmms_eval eval --model openai \
        --model_args "model=$MODEL,base_url=$BASE_URL,api_key=EMPTY,pass_video_url=False,max_frames_num=4,max_retries=1,httpx_trust_env=False,num_concurrent=1" \
        --tasks "$tasks" --include_path "$WORK/$panel/configs" --batch_size 1 \
        --gen_kwargs max_new_tokens=8,temperature=0 --log_samples --fail_on_error --output_path "$WORK/cli-runs/$panel"
done
"$P" "$KIT/score_pairs.py" --inputs "$WORK/payload/requests.jsonl" --cli "$WORK/cli-runs" --out "$WORK/cli-scores"
