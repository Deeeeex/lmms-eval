"""Freeze a small model-independent contrast set drawn from the Charades-STA test annotations."""

import argparse
import hashlib
import itertools
import json
import re
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

DATASET_REVISION = "799008a8e37860e3bbd8418c6e3111b0bc05f648"
ANNOTATION_SHA256 = "db93c3adf4b82ab3b470104e3fc84373a0c95748a9f5483ebaf85b77b5c1a227"
ACTION_FORMS = (
    r"sit|sits|sitting|sat",
    r"stand|stands|standing|stood",
    r"drink|drinks|drinking|drank",
    r"eat|eats|eating|ate",
    r"open|opens|opening|opened",
    r"clos(?:e|es|ing|ed)|shut|shuts|shutting",
    r"read|reads|reading",
    r"walk|walks|walking|walked",
    r"run|runs|running|ran",
    r"throw|throws|throwing|threw",
    r"take|takes|taking|took|pick(?:s|ed|ing)? up",
    r"put|puts|putting|place|places|placing|placed",
    r"hold|holds|holding|held",
    r"wash|washes|washed|washing",
    r"pour|pours|pouring|poured",
    r"undress|undresses|undressed|undressing",
    r"dress|dresses|dressed|dressing",
    r"lie|lies|lying|lay|lays|laying",
)
FAMILIES = [re.compile(r"\b(?:" + family + r")\b") for family in ACTION_FORMS]


def action_family(caption):
    families = [i for i, pattern in enumerate(FAMILIES) if pattern.search(caption.lower())]
    return families[0] if len(families) == 1 else None


def select(parquet_path, count=8):
    assert hashlib.sha256(parquet_path.read_bytes()).hexdigest() == ANNOTATION_SHA256
    docs = pq.read_table(parquet_path).to_pylist()
    parents = defaultdict(list)
    for number, doc in enumerate(docs):
        family = action_family(doc["caption"])
        start, end = doc["timestamp"]
        if family is not None and end - start >= 2.0:
            record = dict(row=number, caption=doc["caption"], start=start, end=end, family=family)
        else:
            record = None
        rows = parents[doc["video"]]  # Preserve first appearance even if this caption is ineligible.
        if record is not None:
            rows.append(record)
    selected = []
    for video, rows in parents.items():
        for first, second in itertools.combinations(rows, 2):
            a, b = sorted((first, second), key=lambda row: row["start"])
            if a["family"] == b["family"] or b["start"] - a["end"] < 1.0:
                continue
            # Exclude an annotated occurrence of the other candidate action inside the target window.
            if any(row["family"] == other["family"] and min(target["end"], row["end"]) > max(target["start"], row["start"])
                   for target, other in ((a, b), (b, a)) for row in rows):
                continue
            early_is_a = len(selected) % 2 == 0
            options = [a["caption"], b["caption"]]
            if not early_is_a:
                options.reverse()
            question = f"Which action is shown in this clip?\nA. {options[0]}\nB. {options[1]}"
            clips = [dict(**a, answer="A" if early_is_a else "B"), dict(**b, answer="B" if early_is_a else "A")]
            selected.append(dict(video=video, question=question, options=options, clips=clips))
            break
        if len(selected) == count:
            break
    assert len(selected) == count
    return dict(dataset="lmms-eval/charades_sta", revision=DATASET_REVISION, annotation_sha256=ANNOTATION_SHA256,
                split="test", total_rows=len(docs), distinct_sources=len(parents), pairs=selected)


def write_configs(selected, work, repo):
    configs = work / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    modes = {"bounded": [], "full": [], "full_unique": []}
    for i, parent in enumerate(selected["pairs"]):
        stem = Path(parent["video"]).stem
        for j, target in enumerate(parent["clips"]):
            doc = dict(question_id=f"{stem}_{target['row']}", question=parent["question"], answer=target["answer"],
                       question_type="paired_action", parent_id=stem, pair_index=i, window_index=j,
                       source_row=target["row"], start=target["start"], end=target["end"])
            modes["bounded"].append(dict(**doc, video=f"{stem}_{target['start']}_{target['end']}"))
            full_doc = dict(**doc, video=parent["video"])
            modes["full"].append(full_doc)
            if j == 0:
                modes["full_unique"].append(full_doc)
    for name, rows in modes.items():
        task = f"charades_paired_{name}"
        data = work / f"{task}.jsonl"
        data.write_text("".join(json.dumps(row) + "\n" for row in rows))
        # The whole-parent-unique task's single-row ANLS scores its first window only.
        # Evaluate its prediction against BOTH labels in the paired analysis.
        config = repo / "lmms_eval/tasks/egotempo/egotempo.yaml"
        (configs / f"{task}.yaml").write_text(
            f"include: {json.dumps(str(config.resolve(strict=True)))}\ntask: {task}\ndataset_path: json\n"
            f"dataset_kwargs:\n  data_files:\n    test: {json.dumps(str(data.resolve(strict=True)))}\n"
            "lmms_eval_specific_kwargs:\n  default:\n    pre_prompt: \"\"\n    post_prompt: \"\\nAnswer with only A or B.\"\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("annotations", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("checkout", type=Path)
    p.add_argument("manifest", type=Path)
    args = p.parse_args()
    panel = select(args.annotations)
    args.manifest.write_text(json.dumps(panel, indent=2) + "\n")
    write_configs(panel, args.work, args.checkout)
