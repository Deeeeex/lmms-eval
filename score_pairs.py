"""Score fixed paired panels from CLI sample JSONL or the locked GPU runner output."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from lmms_eval.tasks.egotempo.utils import _anls_score, _strip_answer_prefix


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def choices(raw, alphabet):
    text = raw.strip().upper()
    exact = re.fullmatch(r"(?:([A-D])|\(([A-D])\)|([A-D])\))\.?", text)
    marker = re.match(r"^(?:\(([A-D])\)|([A-D])[.):])(?:\s|$)", text)
    def unpack(match):
        if not match:
            return None
        letter = next(value for value in match.groups() if value)
        return letter if letter in alphabet else None
    return unpack(exact), unpack(exact) or unpack(marker)


def model_outputs(args, tasks):
    out = {}
    if args.gpu:
        for row in read_rows(args.gpu):
            key = (row['task'], int(row['row']))
            assert key not in out
            out[key] = row['raw_response']
    else:
        for task in tasks:
            paths=list(args.cli.rglob(f'*_samples_{task}.jsonl'))
            if len(paths) != 1:
                raise RuntimeError(f'Expected one CLI result for {task}, found {paths}')
            for row in read_rows(paths[0]):
                key = (task, int(row['doc_id']))
                assert key not in out
                out[key] = row['filtered_resps']
    return out


def summarize(rows):
    result = {'questions': len(rows), 'parents': len({r['source'] for r in rows})}
    for metric in ('strict', 'explicit_option'):
        sums = {}
        by_parent = defaultdict(lambda: [0,0])
        for arm in ('whole','window'):
            sums[arm] = {'correct':sum(r[f'{arm}_{metric}']==r['gold'] for r in rows), 'invalid':sum(r[f'{arm}_{metric}'] is None for r in rows)}
        gains = losses = 0
        for r in rows:
            original = r['whole_'+metric] == r['gold']
            bounded = r['window_'+metric] == r['gold']
            gains += bounded and not original
            losses += original and not bounded
            by_parent[r['source']][0] += original
            by_parent[r['source']][1] += bounded
        sums.update(gained=gains,lost=losses,parents_improved=sum(b>a for a,b in by_parent.values()),parents_tied=sum(b==a for a,b in by_parent.values()),parents_worse=sum(b<a for a,b in by_parent.values()),parents_with_both_right={arm:sum(pair[i]==2 for pair in by_parent.values()) for i,arm in enumerate(('whole','window'))})
        result[metric]=sums
    result['stock_mean_ANLS']={arm:sum(r[arm+'_ANLS'] for r in rows)/len(rows) for arm in ('whole','window')}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True)
    inp=p.add_mutually_exclusive_group(required=True)
    inp.add_argument('--cli',type=Path,help='Directory containing all five task sample JSONLs')
    inp.add_argument('--gpu',type=Path,help='predictions.jsonl from the GPU runner')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    rows=read_rows(args.inputs)
    indexed={(r['task'],r['row']):r for r in rows}
    assert len(indexed) == len(rows) == 50
    output=model_outputs(args,{k[0] for k in indexed})
    assert indexed.keys()==output.keys()
    if args.gpu:
        for r in read_rows(args.gpu):
            orig=indexed[r['task'],r['row']]
            assert all(orig[k]==r[k] for k in ('question_id','source','condition','rgb_sha256','answer'))
    full_charades={r['source']:r for r in rows if r['task']=='charades_paired_full_unique'}
    full_star={r['question_id']:r for r in rows if r['task']=='star_paired_full'}
    window_star={r['question_id']:r for r in rows if r['task']=='star_paired_bounded'}
    primary_c=[(r,full_charades[r['source']]) for r in rows if r['task']=='charades_paired_bounded']
    primary_s=[(r,full_star[r['question_id']]) for r in rows if r['task']=='star_paired_bounded']
    order=[]
    for second in (r for r in rows if r['task']=='star_option_order_bounded'):
        first=next(r for r in window_star.values() if r['source']==second['source'] and r['window_index']==0)
        assert first['answer']!=second['answer'] and first['prompt']==second['prompt']
        assert second['rgb_sha256']==window_star[second['question_id']]['rgb_sha256']
        for r in (first,second):
            order.append((r,full_star[first['question_id']]))
    assert [len(primary_c),len(primary_s),len(order)]==[16,12,4]
    summary={}
    details=[]
    for panel,pairs,alphabet in [('charades',primary_c,'AB'),('star_native_order',primary_s,'ABCD'),('star_fixed_order_supplement',order,'ABCD')]:
        scoring=[]
        for bounded,full in pairs:
            assert bounded['source']==full['source'] and bounded['prompt']==full['prompt']
            target=dict(panel=panel,source=bounded['source'],qid=bounded['question_id'],gold=bounded['answer'],window_row=bounded['row'],whole_row=full['row'])
            for arm,rec in [('whole',full),('window',bounded)]:
                raw=output[rec['task'],rec['row']]
                strict, explicit = choices(raw,alphabet)
                target.update({arm+'_text':raw,arm+'_strict':strict,arm+'_explicit_option':explicit,arm+'_ANLS':_anls_score(_strip_answer_prefix(raw),target['gold'])})
            scoring.append(target)
        summary[panel]=summarize(scoring)
        details.extend(scoring)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'scores.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (args.out/'rows.csv').open('w',newline='') as fh:
        writer=csv.DictWriter(fh,list(details[0]));writer.writeheader();writer.writerows(details)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
