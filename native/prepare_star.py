"""Freeze paired native STAR validation questions and stage their videos for the two CPU CLI arms."""

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch_media import fetch

SOURCE = "https://star-benchmark.s3.us-east.cloud-object-storage.appdomain.cloud/Question_Answer_SituationGraph/STAR_val.json"
EXPECTED_ANNOTATIONS_SHA256 = "c88335ce19281d882cb9b47f8126296cddee864f4ad0cf99bebc9c0a8533097c"
SCOPE = "Disjoint windows on the same parent, identical question stem and different official answer texts. Prefer identical ordered options, then identical unordered options, then shared stems. Within each tier rank by SHA-256 of STAR-val-v1|lexical-first-question-id|lexical-second-question-id. At most one pair per parent; take the first six distinct parents. Selection does not inspect model outputs."


def options(row):
    return [x["choice"] for x in row["choices"]]


def select(data):
    groups = defaultdict(list)
    for i, row in enumerate(data):
        groups[row["video_id"], row["question"]].append((i, row))
    eligible = []
    for key, members in groups.items():
        for (ia, a), (ib, b) in itertools.combinations(members, 2):
            if a["answer"] == b["answer"] or not (a["end"] < b["start"] or b["end"] < a["start"]):
                continue
            oa, ob = options(a), options(b)
            level = 0 if oa == ob else 1 if sorted(oa) == sorted(ob) else 2
            ids = sorted((a["question_id"], b["question_id"]))
            digest = hashlib.sha256(("STAR-val-v1|" + "|".join(ids)).encode()).hexdigest()
            eligible.append((level, digest, key[0], sorted((ia, ib), key=lambda i: data[i]["start"])))
    selected, seen = [], set()
    for level, digest, uid, indexes in sorted(eligible):
        if uid not in seen:
            seen.add(uid)
            selected.append((level, digest, uid, indexes))
            if len(selected) == 6:
                break
    return selected, eligible


def prepare(args):
    raw = args.annotations.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED_ANNOTATIONS_SHA256:
        raise ValueError("The STAR validation annotations differ from the frozen release")
    data = json.loads(raw)
    selected, eligible = select(data)
    work, evidence = args.work.resolve(), args.evidence.resolve()
    work.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    human, docs = [], []
    for pair_idx, (level, digest, uid, indexes) in enumerate(selected):
        for win_idx, i in enumerate(indexes):
            source = data[i]
            choices = options(source)
            ids = [c["choice_id"] for c in source["choices"]]
            assert len(choices) == 4 and len(set(choices)) == 4 and source["answer"] in choices, source["question_id"]
            assert ids == list(range(4)), (source["question_id"], ids)
            stem = source["question"]
            prompt = stem + "\n" + "\n".join(f"{'ABCD'[j]}. {c}" for j,c in enumerate(choices))
            letter = "ABCD"[choices.index(source["answer"])]
            row = dict(question_id=source["question_id"], question=prompt, answer=letter, question_type="STAR_native",
                       parent_id=uid, pair_index=pair_idx, window_index=win_idx, source_row=i, start=source["start"], end=source["end"])
            docs.append(row)
            human.append(dict(**row, question_stem=stem, choices=choices, answer_text=source["answer"], tier=level, selection_hash=digest))
    receipt = dict(dataset="STAR validation", source=SOURCE, sz=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                   total=len(data), selection=SCOPE, eligible_counts=dict(Counter(p[0] for p in eligible)),
                   eligible_parents_by_tier={k:len({p[2] for p in eligible if p[0]==k}) for k in range(3)},
                   selected=len(docs), selected_parents=len(selected), tiers={"0":"same ordered options","1":"same options, different order","2":"different options"}, rows=human)
    (evidence/"manifest.json").write_text(json.dumps(receipt,indent=2)+"\n")
    config_base=args.repo.resolve()/"lmms_eval/tasks/egotempo/egotempo.yaml"
    assert config_base.is_file()
    cdir=work/"configs";cdir.mkdir(exist_ok=True)
    for mode in ("bounded","full"):
        name="star_paired_"+mode
        p=work/(name+".jsonl")
        rows=[{**r,"video": f"{r['parent_id']}_{r['start']}_{r['end']}" if mode=="bounded" else r['parent_id']} for r in docs]
        p.write_text("".join(json.dumps(r)+"\n" for r in rows))
        cfg=f'include: {json.dumps(str(config_base))}\ntask: {name}\ndataset_path: json\ndataset_kwargs:\n  data_files:\n    test: {json.dumps(str(p))}\nlmms_eval_specific_kwargs:\n  default:\n    pre_prompt: ""\n    post_prompt: "\\nAnswer with only A, B, C, or D."\n'
        (cdir/(name+".yaml")).write_text(cfg)
    media=fetch([p[2]+".mp4" for p in selected],args.archive_cache,work/"videos")
    (evidence/"media.json").write_text(json.dumps(media,indent=2)+"\n")
    print({k:v for k,v in receipt.items() if k not in ("rows","selection")})


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("annotations","repo","work","evidence","archive_cache"):
        p.add_argument("--"+key.replace("_","-"),type=Path,required=True)
    prepare(p.parse_args())
