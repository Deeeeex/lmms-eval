"""Certify an optimistic lmms-eval ANLS ceiling on already captured identical requests.

Usage: python native_collision_bound.py test.jsonl baseline.json output.json
Uses only reference answers and the recorded groups. It never needs original video.
"""

import argparse
import json
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from lmms_eval.tasks.egotempo.utils import _anls_score, _levenshtein_distance, _normalize_text


def pair_ceiling(a, b, length, distance):
    """Upper bound for the sum of two scores at a fixed normalized prediction length."""
    den_a, den_b = max(len(a), length), max(len(b), length)
    gap_a, gap_b = abs(len(a) - length), abs(len(b) - length)
    best = Fraction(0)
    # Every true distance to a lies in this finite range. The smallest possible
    # distance to b is bounded by its length gap and the edit triangle inequality.
    for d_a in range(gap_a, den_a + 1):
        d_b = max(gap_b, distance - d_a)
        if d_b > den_b:
            continue
        score_a = Fraction(den_a - d_a, den_a) if 2 * d_a <= den_a else 0
        score_b = Fraction(den_b - d_b, den_b) if 2 * d_b <= den_b else 0
        best = max(best, score_a + score_b)
    return best


def group_ceiling(answers):
    """Every member occurs k-1 times in the pair sum; use a single length for the group."""
    assert len(answers) >= 2 and all(answers)
    pairs = [(a, b, _levenshtein_distance(a, b)) for a, b in combinations(answers, 2)]
    # Beyond twice the longest reference, every score falls strictly below the cutoff.
    return max(
        sum(pair_ceiling(a, b, length, distance) for a, b, distance in pairs) / (len(answers) - 1)
        for length in range(2 * max(map(len, answers)) + 1)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset', 'receipt', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    docs = [json.loads(line) for line in args.dataset.read_text().splitlines()]
    receipt = json.loads(args.receipt.read_text())
    groups = receipt['collision_groups_by_zero_based_row']
    count = sum(map(len, groups))
    assert len(docs) == receipt['registered_requests'] and receipt['sdk_requests_sent'] == len(docs)
    assert len({i for g in groups for i in g}) == count
    upper = Fraction(0)
    records = []
    full_credit = 0
    for indices in groups:
        answers = [_normalize_text(docs[i]['answer']) for i in indices]
        assert len(set(answers)) == len(answers)
        ceiling = group_ceiling(answers)
        witness = max(sum(_anls_score(response, gold) for gold in answers) for response in answers)
        assert float(ceiling) >= witness - 1e-12
        upper += ceiling
        full_credit += 1
        records.append({'rows_zero_based': indices, 'upper_sum_fraction': str(ceiling), 'upper_group_mean': float(ceiling/len(indices)), 'achieved_sum_by_best_single_reference': witness})
    result = {'scope':'Identical payloads produce one shared output, or the same output distribution in expectation. The optimistic bound concerns lmms-eval ANLS, not the paper judge or an observed model.', 'groups':records,'collision_rows':count,'perfect_ANLS_rows_at_most':full_credit,'upper_mean_on_collision_rows':float(upper/count),'upper_mean_on_all_500_assuming_perfect_elsewhere':float((len(docs)-count+upper)/len(docs)),'upper_sum_on_collision_rows_fraction':str(upper)}
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
