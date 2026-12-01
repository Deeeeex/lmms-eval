"""Carry the verified second window's source-PNG oracle into the frozen option-order sensitivity run."""

import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("main_oracle", type=Path)
parser.add_argument("control_rows", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
rows = json.loads(args.main_oracle.read_text())
extras = []
for i, line in enumerate(args.control_rows.read_text().splitlines()):
    control = json.loads(line)
    source = next(r for r in rows if r["task"] == "star_paired_bounded" and r["question_id"] == control["question_id"])
    assert source["target_window"] == [control["start"], control["end"]]
    assert source["source"] == control["parent_id"] + ".mp4"
    prompt = control["question"] + "\nAnswer with only A, B, C, or D."
    assert prompt != source["prompt"]
    extras.append(dict(source, task="star_option_order_bounded", row=i, prompt=prompt))
args.output.write_text(json.dumps(rows+extras, indent=2)+"\n")
