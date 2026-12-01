"""Verify the model's weight shards against the published source snapshot before inference."""
import argparse
import hashlib
import json
from pathlib import Path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_id")
    parser.add_argument("revision")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    release = json.loads(Path(__file__).with_name("published-weights.json").read_text())[args.model_id]
    assert args.revision == release["revision"]
    weights = {p.name for p in args.directory.glob("*.safetensors")}
    assert weights == set(release["weights"]), weights ^ set(release["weights"])
    for name, expected in release["weights"].items():
        f = args.directory / name
        assert f.stat().st_size == expected["bytes"], name
        with f.open("rb") as source:
            assert hashlib.file_digest(source, "sha256").hexdigest() == expected["sha256"], name
    print(f"Verified {len(weights)} weight shards for {args.model_id}@{args.revision}.")
