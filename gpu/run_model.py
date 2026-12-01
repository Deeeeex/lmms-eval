"""Run fixed, lossless frame inputs with a single real Qwen2.5-VL checkpoint."""
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import torch
import transformers
from PIL import Image


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else stream_digest(src)


def stream_digest(src):
    output = hashlib.sha256()
    for chunk in iter(lambda: src.read(8 * 1024 * 1024), b""):
        output.update(chunk)
    return output.hexdigest()


def tensor_fingerprint(tensor):
    data = tensor.detach().contiguous().cpu()
    return {"shape": list(data.shape), "dtype": str(data.dtype),
            "sha256": hashlib.sha256(data.view(torch.uint8).numpy().tobytes()).hexdigest()}


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def run(args):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError("Expected a CUDA or ROCm device for the remote pair.")
    torch.manual_seed(0)
    model_dir = args.model_dir.resolve()
    manifest = args.payload / "requests.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    assert len(rows) == 50, len(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    weights = sorted(model_dir.glob("*.safetensors"))
    if not weights:
        raise FileNotFoundError(f"No safetensors weights under {model_dir}")
    dev = torch.cuda.get_device_properties(0)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    config = {"model_id": args.model_id, "weights_revision": args.revision, "manifest_sha256": digest(manifest),
              "architecture": "Qwen2_5_VLForConditionalGeneration", "dtype": args.dtype, "attention": "sdpa",
              "transformers": transformers.__version__, "torch": torch.__version__, "rocm": torch.version.hip,
              "cuda": torch.version.cuda, "device": dev.name, "vram_bytes": dev.total_memory, "python": platform.python_version(),
              "max_new_tokens": 8, "do_sample": False, "seed": 0,
              "model_files_sha256": {p.name: digest(p) for p in sorted(model_dir.iterdir()) if p.is_file() and p.suffix in (".json",".jinja",".safetensors",".txt")}}
    summary_path = args.output / "environment.json"
    if summary_path.exists() and json.loads(summary_path.read_text()) != config:
        raise RuntimeError("Resume configuration differs; choose a new output directory.")
    atomic_json(summary_path, config)
    print(json.dumps({k:v for k,v in config.items() if k!='model_files_sha256'}), flush=True)

    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(model_dir), torch_dtype=dtype, attn_implementation="sdpa", local_files_only=True).to("cuda:0").eval()
    # One atomic receipt per request permits a clean restart at any row.
    for index, row in enumerate(rows):
        dest = args.output / f"row-{index:03d}.json"
        row_identity = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        if dest.is_file():
            saved = json.loads(dest.read_text())
            if saved["request_sha256"] != row_identity:
                raise RuntimeError(f"Different request at saved row {index}")
            continue
        images = []
        for rel, expected in zip(row["images"], row["rgb_sha256"]):
            with Image.open(args.payload / rel) as img:
                rgb = img.convert("RGB")
            if hashlib.sha256(rgb.tobytes()).hexdigest() != expected:
                raise ValueError(f"Frame mismatch at {row['question_id']}, {rel}")
            images.append(rgb)
        assert len(row["images"]) == len(row["rgb_sha256"]) == len(images) == 4
        message = [{"role":"user","content":[{"type":"image"} for _ in images] + [{"type":"text","text":row["prompt"]}]}]
        formatted = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[formatted], images=images, padding=True, return_tensors="pt").to("cuda:0")
        # Hash exactly what is passed to generate. No input tensors or frames leave the runner.
        forwarded = {k: tensor_fingerprint(inputs[k]) for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw") if k in inputs}
        assert {"input_ids", "pixel_values", "image_grid_thw"}.issubset(forwarded)
        eos_ids = model.generation_config.eos_token_id
        eos_ids = set(eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids])
        with torch.inference_mode():
            start = time.monotonic()
            generated = model.generate(**inputs, do_sample=False, max_new_tokens=8)
            answer_ids = generated[0, inputs.input_ids.shape[1]:].tolist()
            response = processor.decode(answer_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        receipt = {k:row[k] for k in ("task","row","question_id","source","condition","answer","rgb_sha256")}
        receipt.update(request_sha256=row_identity, raw_response=response, generated_ids=answer_ids,
                       processor_inputs=forwarded, finish_reason="length" if len(answer_ids)==8 and answer_ids[-1] not in eos_ids else "stop",
                       num_input_tokens=int(inputs.input_ids.shape[1]), elapsed_seconds=time.monotonic()-start)
        atomic_json(dest, receipt)
        print(json.dumps({'row': index,'task': row['task'],'seconds':round(receipt['elapsed_seconds'],2)}), flush=True)
    files=[args.output / f"row-{i:03d}.json" for i in range(50)]
    assert all(f.is_file() for f in files)
    (args.output / "predictions.jsonl").write_text("".join(json.dumps(json.loads(f.read_text()),ensure_ascii=False)+"\n" for f in files))
    print("Completed 50 verified inferences", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--payload", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--revision", required=True, help="Model registry snapshot revision; weight hashes are also recorded.")
    p.add_argument("--dtype", choices=["bfloat16","float16"], default="bfloat16")
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
