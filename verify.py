"""Verify full-test metrics and paired net corrections using only aggregate counts."""
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'results'


def rows(split, name):
    with (ROOT / split / (name + '.csv')).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def verify(split, policy, expected_n, expected_net):
    prefix = 'full_' if split == 's2' else ''
    errors = {}
    for row in rows(split, 'metrics'):
        if prefix:
            if row['policy'] != policy:
                continue
        elif (row['scope'], row['population']) != ('all', 'full'):
            continue
        arm = row['arm']
        tn, fp, fn, tp = (int(row[prefix + key]) for key in ('tn', 'fp', 'fn', 'tp'))
        if arm in errors or min(tn, fp, fn, tp) < 0 or tn + fp + fn + tp != expected_n or int(row[prefix + 'n']) != expected_n:
            raise ValueError((split, policy, arm, 'counts'))
        errors[arm] = fp + fn
        metrics = dict(accuracy=(tp+tn)/expected_n, precision=tp/(tp+fp) if tp+fp else None,
                       recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn), fpr=fp/(fp+tn))
        for key, value in metrics.items():
            if value is None and not row[prefix + key]:
                continue
            if not math.isclose(value, float(row[prefix + key]), abs_tol=1e-12):
                raise ValueError((split, policy, arm, key))
        print(f"{split.upper()} {policy} {arm}   Recall {metrics['recall']:7.2%}   F1 {metrics['f1']:7.2%}")
    if set(errors) != {'B0', 'B1', 'B2', 'C0', 'C1'}:
        raise ValueError('Incomplete comparison')
    pairs = rows(split, 'paired')
    if prefix:
        pair, = [r for r in pairs if r['policy'] == policy]
        delta = int(pair['improved']) - int(pair['worsened'])
    else:
        pair, = [r for r in pairs if (r['scope'], r['arm'], r['baseline']) == ('all', 'C1', 'C0')]
        delta = int(pair['corrected']) - int(pair['damaged'])
    net = (errors['B0'] - errors['C1'], errors['C0'] - errors['C1'])
    if net != expected_net or net[1] != delta or delta != int(pair['net']):
        raise ValueError((split, policy, 'net corrections'))
    print(f"C1 net corrections vs B0 {net[0]:+,} and vs C0 {net[1]:+,}\n")


if __name__ == '__main__':
    verify('s1', 'U1', 343040, (-210, 262))
    verify('s2', 'U0', 547557, (1060, 1017))
    verify('s2', 'U1', 547557, (157488, 121443))
