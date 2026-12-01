"""Verify the frozen GPU run, its tokenizer decodes and its paired tensor receipts.

The returned inference log includes wall-clock timings. Its file digest identifies
the published run. Compare new inference runs separately with the scoring script.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

from tokenizers import Tokenizer


MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
INPUT_SHA = "6c0f91996fe58295aa63a6769cdc7f3bc66793adaedeb483fb862d3f4b908a08"
ENV_SHA = "8b629ad993457fdc1d65f53f36836675e689deefd089ecf65d8ab7e97adb9431"
WEIGHTS_REGISTRY_SHA = "20accf8bd9060841386db3e720578d67661c68f0e8a23cce0b0c82efff7d8f58"
TOKENIZER_SHA = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
PREDICTION_SHA = "634e0a9cafd852aa7b11bd957379cd55ddd538bb95525a5958f692c4bd18e3e8"
CALLS = {
    "charades_paired_bounded": 16,
    "charades_paired_full_unique": 8,
    "star_paired_bounded": 12,
    "star_paired_full": 12,
    "star_option_order_bounded": 2,
}
TENSOR_TYPES = {
    "input_ids": "torch.int64",
    "attention_mask": "torch.int64",
    "image_grid_thw": "torch.int64",
    "pixel_values": "torch.float32",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_file(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    require(actual == expected, f"{path}: expected SHA-256 {expected}, got {actual}")


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def positive_int(value):
    return type(value) is int and value > 0


def is_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def verify_tensors(receipts, tokens, label):
    require(isinstance(receipts, dict) and set(receipts) == set(TENSOR_TYPES),
            f"{label}: four processor tensor receipts required")
    for name, dtype in TENSOR_TYPES.items():
        receipt = receipts[name]
        require(receipt["dtype"] == dtype and is_digest(receipt["sha256"]),
                f"{label}: invalid dtype or digest for {name}")
    for name in ("input_ids", "attention_mask"):
        require(receipts[name]["shape"] == [1, tokens], f"{label}: invalid {name} shape")
    require(receipts["image_grid_thw"]["shape"] == [4, 3], f"{label}: invalid image grid")
    shape = receipts["pixel_values"]["shape"]
    require(isinstance(shape, list) and len(shape) == 2 and all(positive_int(x) for x in shape),
            f"{label}: invalid pixel tensor shape")


def verify_response(frame, row, tokenizer):
    label = f"{row['task']}[{row['row']}]"
    for name in ("task", "row", "question_id", "source", "condition", "answer", "rgb_sha256"):
        require(frame[name] == row[name], f"{label}: input and response disagree on {name}")
    encoded_request = json.dumps(frame, sort_keys=True).encode()
    request_sha = hashlib.sha256(encoded_request).hexdigest()
    require(row["request_sha256"] == request_sha, f"{label}: request digest mismatch")
    frames = row["rgb_sha256"]
    require(len(frames) == 4 and all(is_digest(x) for x in frames), f"{label}: invalid RGB digests")
    tokens = row["num_input_tokens"]
    require(positive_int(tokens), f"{label}: invalid input token count")
    verify_tensors(row.get("processor_inputs"), tokens, label)
    ids = row["generated_ids"]
    require(isinstance(ids, list) and 0 < len(ids) <= 8 and all(type(x) is int and x >= 0 for x in ids),
            f"{label}: invalid generated token IDs")
    require(tokenizer.decode(ids, skip_special_tokens=True) == row["raw_response"],
            f"{label}: decoded tokens and raw response disagree")
    require(row["finish_reason"] in ("stop", "length"), f"{label}: unknown finish reason")
    elapsed = row["elapsed_seconds"]
    require(math.isfinite(elapsed) and elapsed > 0, f"{label}: invalid elapsed time")


def paired_receipts(inputs, predictions):
    full_charades = {r["source"]: r for r in inputs if r["task"] == "charades_paired_full_unique"}
    full_star = {r["question_id"]: r for r in inputs if r["task"] == "star_paired_full"}
    pairs = []
    for bounded in inputs:
        if bounded["task"] == "charades_paired_bounded":
            full = full_charades[bounded["source"]]
        elif bounded["task"] == "star_paired_bounded":
            full = full_star[bounded["question_id"]]
        else:
            continue
        require(bounded["prompt"] == full["prompt"], f"{bounded['question_id']}: paired prompts differ")
        before = predictions[full["task"], full["row"]]
        after = predictions[bounded["task"], bounded["row"]]
        pair = {
            "qid": bounded["question_id"],
            "same_token_count": before["num_input_tokens"] == after["num_input_tokens"],
            "same_rgb_sequence": before["rgb_sha256"] == after["rgb_sha256"],
        }
        for name in TENSOR_TYPES:
            pair["same_" + name] = before["processor_inputs"][name] == after["processor_inputs"][name]
        pairs.append(pair)
    require(len(pairs) == 28, "expected 28 primary pairs")
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "env", "predictions", "weights", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--tokenizer-json", required=True, type=Path)
    args = parser.parse_args()

    verify_file(args.inputs, INPUT_SHA)
    verify_file(args.env, ENV_SHA)
    verify_file(args.weights, WEIGHTS_REGISTRY_SHA)
    verify_file(args.predictions, PREDICTION_SHA)
    verify_file(args.tokenizer_json, TOKENIZER_SHA)
    env = json.loads(args.env.read_text())
    require(env["model_id"] == MODEL and env["manifest_sha256"] == INPUT_SHA,
            "model or manifest disagrees with the frozen run")
    require(env["do_sample"] is False and env["max_new_tokens"] == 8, "generation configuration differs")
    published = json.loads(args.weights.read_text())[MODEL]
    expected = {name: item["sha256"] for name, item in published["weights"].items()}
    measured = {name: digest for name, digest in env["model_files_sha256"].items()
                if name.endswith(".safetensors")}
    require(len(expected) == 5 and measured == expected, "recorded and published weight digests differ")
    require(env["model_files_sha256"]["tokenizer.json"] == TOKENIZER_SHA, "recorded tokenizer differs")
    tokenizer = Tokenizer.from_file(str(args.tokenizer_json))

    inputs, predictions = read_rows(args.inputs), read_rows(args.predictions)
    require(len(inputs) == len(predictions) == 50, "expected 50 inputs and 50 responses")
    calls = Counter(r["task"] for r in predictions)
    require(calls == CALLS, f"unexpected counts by task: {calls}")
    indexed = {}
    for frame, prediction in zip(inputs, predictions):
        key = (prediction["task"], prediction["row"])
        require(key not in indexed, f"duplicate row {key}")
        verify_response(frame, prediction, tokenizer)
        indexed[key] = prediction

    pairs = paired_receipts(inputs, indexed)
    result = {
        "model": MODEL,
        "model_version_recorded": env["weights_revision"],
        "matches_hf_checkpoint": published["revision"],
        "device": env["device"],
        "dtype": env["dtype"],
        "matched_weight_files": len(expected),
        "all_weight_bytes": sum(w["bytes"] for w in published["weights"].values()),
        "manifest_sha256": INPUT_SHA,
        "prediction_file_sha256": PREDICTION_SHA,
        "predictions_verified": len(indexed),
        "tokenizer_decodes_verified": len(indexed),
        "tensor_receipts": len(indexed),
        "calls_by_task": dict(calls),
        "paired_equal_counts": {k: sum(row[k] for row in pairs) for k in pairs[0] if k != "qid"},
        "pairs": pairs,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "pairs"}, indent=2))


if __name__ == "__main__":
    main()
