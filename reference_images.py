"""Hash each selected source image before the OpenAI PNG encoder's object-ID cache is consulted."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from unittest.mock import patch

import decord
import numpy as np
from PIL import Image
from qwen_vl_utils import fetch_video


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(trace, video_dir):
    result = []
    for row in trace:
        cfg = dict(type="video", video=str(video_dir / row["source"]), nframes=4)
        start, end = row["bound"]
        if start is not None:
            cfg["video_start"] = start
        if end is not None:
            cfg["video_end"] = end
        original = decord.VideoReader.get_batch
        indices = []

        def trace_read(reader, idx):
            indices.extend(int(i) for i in idx)
            return original(reader, idx)

        with patch.object(decord.VideoReader, "get_batch", trace_read):
            frames = fetch_video(cfg)
        assert indices == row["ordinals"], (indices, row["ordinals"])
        originals = []
        for frame in frames:
            image = Image.fromarray(frame.permute(1, 2, 0).numpy().astype(np.uint8))
            blob = io.BytesIO()
            image.save(blob, format="PNG")
            originals.append(dict(size=image.size, rgb_sha256=sha(image.convert("RGB").tobytes()), encoded_sha256=sha(blob.getvalue())))
        assert len(originals) == 4
        result.append(dict(**row, pre_cache_images=originals))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("video_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(json.loads(args.trace.read_text()), args.video_dir)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    different = sum(expected["encoded_sha256"] != observed["encoded_sha256"] for row in result for expected, observed in zip(row["pre_cache_images"], row["images"]))
    print(f"{len(result)} requests, {different} previous offline serialized slots differ from corresponding source slot")
