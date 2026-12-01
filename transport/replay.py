"""Replay official EgoTempo annotations at the SDK request boundary, without a model."""

import argparse
import hashlib
import json
import os
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import av
import httpx
import lmms_eval
import numpy as np
from lmms_eval.api.task import ConfigurableMessagesTask
from lmms_eval.models.chat.openai import OpenAICompatible
from lmms_eval.utils import load_yaml_config
from openai import OpenAI


def stage(docs, cache):
    cache.mkdir(parents=True, exist_ok=True)
    # Passthrough never decodes this stand-in, but its timeline covers every annotation.
    standin = cache / "standin.mp4"
    if not standin.exists():
        with av.open(str(standin), "w") as video:
            stream = video.add_stream("mpeg4", rate=Fraction(1, 10))
            stream.width = stream.height = 32
            stream.pix_fmt = "yuv420p"
            for index in range(800):
                rgb = np.full((32, 32, 3), index % 240, dtype=np.uint8)
                video.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
            video.mux(stream.encode(None))
    for uid in {doc["video"].rsplit("_", 2)[0] for doc in docs}:
        path = cache / f"{uid}.mp4"
        if not path.exists():
            os.link(standin, path)


def capture(args):
    docs = [json.loads(line) for line in args.dataset.read_text().splitlines()]
    original = json.loads(args.original.read_text())["annotations"]
    for fields in ["question_id", "clip_id", "question", "answer"]:
        assert [d[fields] for d in docs] == [d[fields] for d in original]
    assert all(d["clip_id"] == d["video"] for d in docs)
    assert len(docs) == 500

    directory = args.media_dir.resolve()
    stage(docs, directory)
    os.environ["EGOTEMPO_VIDEO_DIR"] = str(directory)
    config = load_yaml_config(Path(lmms_eval.__file__).parent / "tasks/egotempo/egotempo.yaml")
    config.update(dataset_path="json", dataset_kwargs={"data_files": {"test": str(args.dataset.resolve())}})
    task = ConfigurableMessagesTask(config=config, model_name="openai")
    task.build_all_requests()
    target = OpenAICompatible(
        model_version="capture",
        api_key="local",
        base_url="http://localhost/v1",
        max_frames_num=32,
        pass_video_url=True,
        num_concurrent=1,
        httpx_trust_env=False,
    )
    target.task_dict = {"egotempo": task.dataset}
    bodies = []

    def respond(request):
        assert request.url.path == "/v1/chat/completions"
        bodies.append(json.loads(request.content))
        response = {
            "id": "capture",
            "model": "capture",
            "object": "chat.completion",
            "created": 0,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "captured"}, "finish_reason": "stop"}],
        }
        return httpx.Response(200, json=response)

    target.client.close()
    target.client = OpenAI(
        api_key="local",
        base_url="http://localhost/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )
    payload_groups = defaultdict(list)
    errors = []
    for req in task.instances:
        _, messages, _, i, *_ = req.args
        uid, start, end = docs[i]["video"].rsplit("_", 2)
        media = messages(docs[i])[0]["content"][0]
        path = directory / f"{uid}.mp4"
        assert (media["url"], media["start_time"], media["end_time"]) == (str(path), float(start), float(end))
        before = len(bodies)
        try:
            target.generate_until([req])
        except ValueError as exc:
            assert args.expect == "rejected", str(exc)
            assert "pass_video_url" in str(exc), str(exc)
            assert len(bodies) == before
            errors.append(str(exc))
        else:
            assert args.expect == "sent"
            assert len(bodies) == before + 1
            body = bodies[-1]
            assert body["messages"][0]["content"][0] == {"type": "video_url", "video_url": {"url": path.as_uri()}}
            assert body["media_io_kwargs"] == {"video": {"num_frames": 32}}
            digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
            payload_groups[digest].append(i)
    target.client.close()
    collisions = []
    for rows in payload_groups.values():
        if len({docs[i]["video"] for i in rows}) > 1:
            collisions.append(rows)
            for i, j in combinations(rows, 2):
                a, b = map(float, docs[i]["video"].rsplit("_", 2)[1:])
                c, d = map(float, docs[j]["video"].rsplit("_", 2)[1:])
                assert b < c or d < a
                assert docs[i]["answer"].strip() != docs[j]["answer"].strip()
    report = {
        "verified_author_rows": len(docs),
        "registered_requests": len(task.instances),
        "sdk_requests_sent": len(bodies),
        "distinct_http_payloads": len(payload_groups),
        "rejected_before_http": len(errors),
        "collision_groups_by_zero_based_row": collisions,
        "records_in_collision_groups": sum(map(len, collisions)),
        "disjoint_pairs": sum(len(list(combinations(group, 2))) for group in collisions),
        "error_example": errors[0] if errors else None,
    }
    if args.expect == "sent":
        assert (len(bodies), len(payload_groups), len(collisions)) == (500, 494, 4)
    else:
        assert len(errors) == 500 and not bodies
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="The task's pinned test.jsonl")
    parser.add_argument("original", type=Path, help="Google's pinned egotempo_openQA.json")
    parser.add_argument("media_dir", type=Path, help="Scratch directory for stand-in parent videos")
    parser.add_argument("expect", choices=("sent", "rejected"))
    parser.add_argument("out", type=Path)
    capture(parser.parse_args())
