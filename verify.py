"""Verify frozen inputs, annotation selections, source files, frame order and decoded RGB."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(work):
    expect = json.loads(Path(__file__).with_name("expected.json").read_text())
    outputs = work / "receipts"
    assert sha(outputs / "manifest.json") == expect["charades_manifest_sha256"]
    assert sha(outputs / "native/manifest.json") == expect["star_manifest_sha256"]
    for name, digest in expect["sources"].items():
        loc = [p / "videos" / name for p in (work/"charades", work/"star") if (p/"videos"/name).is_file()]
        assert len(loc) == 1 and sha(loc[0]) == digest, name
    payload = work/"payload"
    prompts = payload/"requests.jsonl"
    rows = [json.loads(line) for line in prompts.read_text().splitlines()]
    assert len(rows) == expect["rows"]
    imgs = set()
    for row, baseline in zip(rows, expect["requests"], strict=True):
        assert {k: row[k] for k in baseline} == baseline, (row["task"], row["question_id"])
        assert len(row["images"]) == len(row["rgb_sha256"]) == 4
        for relative, rgb_hash in zip(row["images"], row["rgb_sha256"], strict=True):
            if relative not in imgs:
                with Image.open(payload/relative) as image:
                    assert image.format == "PNG" and image.mode == "RGB"
                    assert hashlib.sha256(image.tobytes()).hexdigest() == rgb_hash, relative
                imgs.add(relative)
    assert sha(prompts) == expect["requests_sha256"]
    assert sum(len(r["images"]) for r in rows) == expect["slots"] and len(imgs) == expect["unique_images"]
    print(f"Verified {len(expect['sources'])} parent videos, {len(rows)} requests, {expect['slots']} frame slots and {len(imgs)} unique PNGs. Request SHA-256 {sha(prompts)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    verify(p.parse_args().work)
