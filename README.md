# Reproduce clip-window validation for lmms-eval #1731

The native EgoTempo replay checks whether the OpenAI-compatible adapter can distinguish annotated time windows on the same parent file. The paired visual experiment asks what happens when a fixed four-frame sampler sees the full video or the requested window. It uses 14 publicly released Charades videos, eight adapted Charades-STA question pairs, and six native STAR validation question pairs. All native STAR choices retain their published order. Two additional bounded requests share the option order of the first window in their pair. The model output and benchmark interpretation belong to these selected panels. [PR #1731](https://github.com/EvolvingLMMs-Lab/lmms-eval/pull/1731) · [EgoTempo definitions](https://github.com/google-research-datasets/egotempo/tree/7022ba77b4d89f51cf34e499767995ccd5c90c7a) · [STAR protocol](https://github.com/csbobby/STAR_Benchmark/tree/8c3971891609e9c8e0665ffa0de1b28a0bfc166d)

[Measured results and per-question responses](results/README.md)

## Prepare the code

Run from the extracted kit with Python 3.11, Git and curl. Put all downloaded data and generated outputs under a work directory that has at least 1 GB of free space, plus model storage if running inference.

```sh
export KIT="$PWD"
export WORK="$HOME/clip-window-review"
mkdir -p "$WORK"
export REPO="$WORK/lmms-eval"
git clone https://github.com/EvolvingLMMs-Lab/lmms-eval.git "$REPO"
git -C "$REPO" fetch origin refs/pull/1731/head
git -C "$REPO" checkout --detach 120199551ba869237ee856d6a4d015f7a67630a7
python3.11 -m venv "$WORK/venv"
. "$WORK/venv/bin/activate"
python -m pip install -e "$REPO" -r "$KIT/requirements-frames.txt"
```

The input dependencies select Decord for the platform. The reference input build used macOS arm64, `eva-decord==0.6.1`, PyAV 17.1.0, PyTorch 2.13.0, torchvision 0.28.0, Pillow 13.0.0 and NumPy 2.4.6. The Linux entry uses the official `decord` wheel. The verifier checks the decoded RGB hashes on the installed stack.

## Native transport replay without Ego4D footage

```sh
git -C "$REPO" worktree add --detach "$WORK/base" 096b24900e109fb52916e4c7f12ae41dc3913dc0
sh "$KIT/transport/reproduce.sh" "$WORK/base" "$REPO" "$WORK/transport"
```

This verifies the pinned public task table against the author's 500 original annotations. The SDK uses a local recording transport and placeholder parent files. Inspect `transport/baseline.json`, `patched.json` and `anls-bound.json`. Expected outcomes are 500 emitted requests with 494 distinct bodies on the base revision, and 500 rejections before HTTP on the PR. The ANLS bound conditions on a shared response or a shared response distribution and is a theoretical upper bound.

## Retrieve and rebuild the real-video panels

```sh
sh "$KIT/rebuild.sh" "$REPO" "$WORK/panels"
python "$KIT/verify.py" "$WORK/panels"
```

The rebuild checks both annotation digests, deterministically selects the panels, fetches only the required MP4 members from the pinned archive, and traces the actual task/frame-reader path. It reads about 60 MB of STAR annotations, 4 MiB of ZIP trailers, and 33 MB of compressed video members. All 14 source video hashes, 50 request IDs, and 200 ordered RGB hashes are pinned in `expected.json`. The generated `panels/payload/requests.jsonl` must hash to `6c0f91996fe58295aa63a6769cdc7f3bc66793adaedeb483fb862d3f4b908a08`. The 160 unique PNGs are verified from their decoded RGB values. `panels/receipts` contains the window coordinates, source presentation times and hashes for each encoding stage. [Charades-STA source archive](https://huggingface.co/datasets/lmms-eval/charades_sta/tree/799008a8e37860e3bbd8418c6e3111b0bc05f648) · [STAR validation annotations](https://star-benchmark.s3.us-east.cloud-object-storage.appdomain.cloud/Question_Answer_SituationGraph/STAR_val.json)

## Run and score a model

For the GPU path, install a compatible accelerator-enabled PyTorch and Transformers with `Qwen2_5_VLForConditionalGeneration`. The runner uses greedy generation, eight output tokens and a contiguous four-image prompt. It records checkpoint digests, image hashes, exact input tensor fingerprints, generated token IDs and raw predictions. Model downloads require additional disk capacity. The frozen 7B model is about 16.6 GB in BF16 safetensors.

```sh
export MODEL_ID=Qwen/Qwen2.5-VL-7B-Instruct
export REVISION=cc594898137f460bfe9f0759e9844b3ce807cfb5
export MODEL_DIR="$WORK/Qwen2.5-VL-7B-Instruct"
hf download "$MODEL_ID" --revision "$REVISION" --local-dir "$MODEL_DIR" --include '*.safetensors' '*.json' '*.txt' '*.jinja'
python "$KIT/gpu/verify_weights.py" "$MODEL_ID" "$REVISION" "$MODEL_DIR"
python "$KIT/gpu/run_model.py" --payload "$WORK/panels/payload" --model-dir "$MODEL_DIR" \
  --model-id "$MODEL_ID" --revision "$REVISION" --dtype bfloat16 --output "$WORK/gpu"
python "$KIT/score_pairs.py" --inputs "$WORK/panels/payload/requests.jsonl" --gpu "$WORK/gpu/predictions.jsonl" --out "$WORK/scores"
# Validate the archived run against the reconstructed rows and published tokenizer.
python "$KIT/gpu/accept_results.py" "$WORK/panels/payload/requests.jsonl" "$KIT/results/gpu/environment.json" \
  "$KIT/results/gpu/predictions.jsonl" "$KIT/gpu/published-weights.json" "$WORK/acceptance.json" \
  --tokenizer-json "$MODEL_DIR/tokenizer.json"
```

For the public CLI, serve the smaller Qwen model locally with Transformers 5.17.0 and its serving dependencies. From the same shell, wait for the initialized service before launching the CLI.

```sh
export MODEL="$WORK/Qwen3.5-0.8B"
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir "$MODEL" \
  model.safetensors-00001-of-00001.safetensors model.safetensors.index.json chat_template.jinja config.json \
  preprocessor_config.json tokenizer.json tokenizer_config.json video_preprocessor_config.json
export BASE_URL=http://127.0.0.1:8000/v1
OMP_NUM_THREADS=4 transformers serve "$MODEL" --device cpu --dtype float32 --reasoning off --host 127.0.0.1 --port 8000 &
# Once the service is listening, run this command.
sh "$KIT/cli.sh" "$REPO" "$WORK/panels"
```

The CLI runs through the registered EgoTempo task functions and samples local frames. The GPU runner independently feeds the verified pre-cache RGB images into the model's processor. The stock CLI encoder can occasionally repeat a prior image in the same request, so its transmitted frames can differ from the intended source sequence. The Charades whole-parent control is evaluated once per parent and its answer is scored against both of the paired labels. `score_pairs.py` produces per-question results, format failures, changed outcomes and parent-level counts.
