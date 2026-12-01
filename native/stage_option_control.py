"""For each same-choice-set pair, put both questions in its first window's official order."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("manifest", type=Path)
p.add_argument("work", type=Path)
p.add_argument("out", type=Path)
args = p.parse_args()
groups = defaultdict(list)
rows = json.loads(args.manifest.read_text())["rows"]
for row in rows:
    if row["tier"] == 1:
        groups[row["pair_index"]].append(row)
assert len(groups) == 2
controls = []
items = []
for pair in sorted(groups):
    first, second = sorted(groups[pair], key=lambda row: row["window_index"])
    assert first["choices"] != second["choices"] and set(first["choices"]) == set(second["choices"])
    assert first["question_stem"] == second["question_stem"]
    assert first["answer_text"] != second["answer_text"]
    doc = {k:second[k] for k in ("question_id","question_type","parent_id","pair_index","window_index","source_row","start","end")}
    doc["video"] = f'{second["parent_id"]}_{second["start"]}_{second["end"]}'
    doc["question"] = first["question"]
    doc["answer"] = "ABCD"[first["choices"].index(second["answer_text"])]
    controls.append(doc)
    items.append(dict(parent=first["parent_id"],first_id=first["question_id"],second_id=second["question_id"],
                      prompt=doc["question"],first_answer=first["answer"],second_answer=doc["answer"],
                      first_gold=first["answer_text"],second_gold=second["answer_text"],
                      native_second_option_order=second["choices"],shared_order=first["choices"]))
assert [d["parent_id"] for d in controls] == ["JBJGX","98W87"]
name="star_option_order_bounded"
work=args.work.resolve()
staged=work/(name+".jsonl")
staged.write_text("".join(json.dumps(d)+"\n" for d in controls))
base=(work/"configs/star_paired_bounded.yaml").read_text()
text=base.replace("star_paired_bounded",name)
(work/"configs"/(name+".yaml")).write_text(text)
args.out.write_text(json.dumps(items,indent=2)+"\n")
print(name, len(controls))
