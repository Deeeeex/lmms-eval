"""Trace the selected ordinals, source presentation times and sent image hashes without inference."""

import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
from unittest.mock import patch

import av
import decord
from PIL import Image
from lmms_eval.api.task import ConfigurableMessagesTask
from lmms_eval.protocol import ChatMessages
from lmms_eval.utils import load_yaml_config


def sha(data):
    return hashlib.sha256(data).hexdigest()


def probe(work, output, prefix="charades_paired", full_arm="full_unique"):
    os.environ["EGOTEMPO_VIDEO_DIR"] = str(work / "videos")
    timestamps = {}
    records = []
    for name in ("bounded", full_arm):
        task_name = f"{prefix}_{name}"
        config = load_yaml_config(work / f"configs/{task_name}.yaml")
        task = ConfigurableMessagesTask(config=config, model_name="openai")
        task.build_all_requests()
        for req in task.instances:
            _, make_messages, _, i, *_ = req.args
            doc = task.dataset["test"][i]
            msgs = make_messages(doc)
            video, text = msgs[0]["content"]
            source = Path(video["url"])
            if source not in timestamps:
                with av.open(str(source)) as file:
                    pts = [float(frame.pts * frame.time_base) for frame in file.decode(video=0)]
                    assert pts == sorted(pts)
                    timestamps[source] = pts
            indices = []
            original = decord.VideoReader.get_batch

            def trace(reader, idx):
                indices.extend(int(n) for n in idx)
                return original(reader, idx)

            with patch.object(decord.VideoReader, "get_batch", trace):
                outgoing = ChatMessages(messages=msgs).to_openai_messages(video_kwargs={"nframes": 4}, pass_video_url=False)
            images = []
            for part in outgoing[0]["content"]:
                if part["type"] != "image_url":
                    continue
                blob = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
                with Image.open(io.BytesIO(blob)) as image:
                    rgb = image.convert("RGB")
                    images.append(dict(size=rgb.size, rgb_sha256=sha(rgb.tobytes()), encoded_sha256=sha(blob)))
            assert len(indices) == len(images) == 4
            seconds = [timestamps[source][n] for n in indices]
            within = [doc["start"] <= s <= doc["end"] for s in seconds]
            records.append(dict(task=task_name, row=i, source=source.name, source_row=doc["source_row"],
                                question_id=doc["question_id"], bound=[video.get("start_time"), video.get("end_time")],
                                target_window=[doc["start"], doc["end"]], prompt=text["text"], src_frames=len(timestamps[source]),
                                ordinals=indices, pts_seconds=seconds, inside_closed_target_interval=within, images=images))
    output.write_text(json.dumps(records, indent=2) + "\n")
    print(f"Traced {len(records)} requests. Bounded frames inside:",
          sum(sum(r["inside_closed_target_interval"]) for r in records if r["task"].endswith("bounded")))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("work", type=Path)
    args.add_argument("output", type=Path)
    args.add_argument("--prefix", default="charades_paired")
    args.add_argument("--full-arm", default="full_unique")
    parsed = args.parse_args()
    probe(parsed.work, parsed.output, parsed.prefix, parsed.full_arm)
