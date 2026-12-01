"""Build the 50 private real-video model inputs and verify every RGB frame against the pre-cache oracle."""
import argparse
import hashlib
import io
import json
import os
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import decord
import numpy as np
from PIL import Image
from qwen_vl_utils import fetch_video


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_frame(image, directory, expected):
    rgb = image.convert("RGB")
    key = sha(rgb.tobytes())
    if key != expected["rgb_sha256"] or list(rgb.size) != expected["size"]:
        raise ValueError(f"Decoded frame differs from the independently captured reference {expected['rgb_sha256']}")
    path = directory / "images" / (key + ".png")
    if not path.exists():
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        if sha(buf.getvalue()) != expected["encoded_sha256"]:
            raise ValueError(f"Lossless PNG encoding mismatch for {key}")
        tmp = path.with_suffix(".part")
        tmp.write_bytes(buf.getvalue())
        os.replace(tmp, path)
    return path.relative_to(directory).as_posix()


def build(evidence, charades, star, destination):
    files = [(evidence / "source-images.json", charades), (evidence / "native/source-images-with-order-control.json", star)]
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "images").mkdir(exist_ok=True)
    tasks, decoded, requests, stored = {}, {}, [], {}
    for reference_path, work in files:
        for row in json.loads(reference_path.read_text()):
            task = row["task"]
            if task not in tasks:
                tasks[task] = [json.loads(line) for line in (work / (task + ".jsonl")).read_text().splitlines()]
            source_doc = tasks[task][row["row"]]
            assert source_doc["question_id"] == row["question_id"]
            suffix = "\nAnswer with only A or B." if task.startswith("charades_") else "\nAnswer with only A, B, C, or D."
            assert source_doc["question"] + suffix == row["prompt"]
            source = work / "videos" / row["source"]
            start, end = row["bound"]
            key = (str(source), start, end)
            refs = row["pre_cache_images"]
            assert len(refs) == len(row["ordinals"]) == 4
            if key not in decoded:
                cfg = dict(video=str(source), type="video", nframes=4)
                if start is not None:
                    cfg["video_start"] = start
                if end is not None:
                    cfg["video_end"] = end
                get_batch = decord.VideoReader.get_batch
                ordinals = []

                def trace(reader, indices):
                    ordinals.extend(int(k) for k in indices)
                    return get_batch(reader, indices)

                with patch.object(decord.VideoReader, "get_batch", trace):
                    frames = fetch_video(cfg)
                assert ordinals == row["ordinals"]
                outputs = []
                for frame, ref in zip(frames, refs, strict=True):
                    image = Image.fromarray(frame.permute(1, 2, 0).numpy().astype(np.uint8))
                    outputs.append(write_frame(image, destination, ref))
                decoded[key] = (ordinals, outputs)
            ordinals, paths = decoded[key]
            assert ordinals == row["ordinals"]
            for path, ref in zip(paths, refs, strict=True):
                assert Path(path).stem == ref["rgb_sha256"]
                assert path not in stored or stored[path] == ref
                stored[path] = ref
            requests.append(dict(task=task,row=row["row"],question_id=row["question_id"],source=row["source"],
                                 condition="full" if start is None and end is None else "bounded",prompt=row["prompt"],
                                 images=paths,rgb_sha256=[r["rgb_sha256"] for r in refs],answer=source_doc["answer"],
                                 pair_index=source_doc["pair_index"],window_index=source_doc["window_index"],
                                 source_row=row["source_row"],ordinals=ordinals,pts_seconds=row["pts_seconds"]))
    counts = Counter(r["task"] for r in requests)
    assert counts == {"charades_paired_bounded":16, "charades_paired_full_unique":8, "star_paired_bounded":12, "star_paired_full":12, "star_option_order_bounded":2}
    assert len({(r["task"],r["row"]) for r in requests}) == 50
    for rel, ref in stored.items():
        blob = (destination / rel).read_bytes()
        assert sha(blob) == ref["encoded_sha256"]
        with Image.open(io.BytesIO(blob)) as im:
            assert im.format == "PNG" and im.mode == "RGB"
            assert list(im.size) == ref["size"] and sha(im.tobytes()) == ref["rgb_sha256"]
    unrelated = set(p.relative_to(destination).as_posix() for p in (destination / "images").glob("*.png")) - set(stored)
    if unrelated:
        raise ValueError("Destination contains images outside the frozen manifest")
    content = "".join(json.dumps(r) + "\n" for r in requests)
    tmp = destination / "requests.jsonl.part"
    tmp.write_text(content)
    os.replace(tmp, destination / "requests.jsonl")
    result = dict(tasks=counts, rows=len(requests), verified_slots=sum(len(r["images"]) for r in requests),
                  unique_pngs=len(stored), png_bytes=sum((destination/r).stat().st_size for r in stored),
                  requests_sha256=sha((destination/"requests.jsonl").read_bytes()),
                  charades_oracle_sha256=sha(files[0][0].read_bytes()),star_oracle_sha256=sha(files[1][0].read_bytes()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("evidence","charades","star","destination","receipt"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    result = build(args.evidence.resolve(),args.charades.resolve(),args.star.resolve(),args.destination.resolve())
    args.receipt.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
