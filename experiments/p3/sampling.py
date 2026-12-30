"""Build Track A inputs from the frozen S2-A validation run only."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from experiments.p0.audit import RAW, ROOT
from experiments.p1.prepare import BASE, DAYS, check, digest, verify, write_json
from experiments.p1.splits import SPLITS, TRAIN, VALIDATION

FREEZE = ROOT / 'knowledge/p1/s2a_freeze.json'
PLAN = 's2a_LightGBM_m42'
SEED = 42
PILOT = 64


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def partition(groups, target=PILOT):
    """Keep identical feature vectors together, independently of ground truth."""
    keys, counts = np.unique(groups, return_counts=True)
    order = sorted(range(len(keys)), key=lambda i: hashlib.sha256(
        f'{SEED}:{keys[i]}'.encode()).digest())
    chosen, left = [], target
    for i in order:
        if counts[i] <= left:
            chosen.append(keys[i])
            left -= int(counts[i])
        if not left:
            break
    check(not left and len(groups) > target, 'Cannot isolate pilot groups')
    return np.isin(groups, chosen)


def validate(pred, ids, labels, policy):
    border = policy['defer'][policy['primary']]
    scores = pred['p_attack']
    check(len(ids) == policy['validation_n'] and np.array_equal(pred['row_id'], ids)
          and np.array_equal(pred['y'], labels), 'Validation ID or label mismatch')
    check(scores.shape == ids.shape and np.all((scores >= 0) & (scores <= 1)), 'Invalid scores')
    mask = abs(scores - policy['threshold']) <= border['margin']
    check(np.array_equal(pred['is_deferred'], mask) and mask.sum() == border['accepted_count']
          and np.array_equal(pred['predicted_label'], scores >= policy['threshold']), 'Policy mismatch')
    return ids[mask], scores[mask]


def features(rows, ids, meta):
    values = {}
    for day in np.unique(rows['day'][ids]):
        check(day <= 3, 'Unexpected day')
        path = RAW / (DAYS[day] + '.csv')
        check(digest(path) == meta['raw_sha256'][path.name], 'CSV mismatch')
        wanted = {int(rows[i]['id']): int(i) for i in ids if rows[i]['day'] == day}
        with path.open(encoding='utf-8-sig', newline='') as f:
            header = next(csv.reader(f))
            check(header[6:7] + header[8:-2] == meta['features'], 'Feature schema mismatch')
            for number, line in enumerate(f, 1):
                if number in wanted:
                    row = next(csv.reader([line]))
                    check(int(row[0]) == number and len(row) == len(header), 'Row mismatch')
                    vector = list(map(float, row[6:7] + row[8:-2]))
                    check(all(map(math.isfinite, vector)), 'Non-finite flow')
                    values[wanted.pop(number)] = dict(zip(meta['features'], vector, strict=True))
                    if not wanted:
                        break
        check(not wanted, 'Missing rows')
    return values


def prepare():
    freeze = read(FREEZE)
    meta = verify(BASE)
    split = verify(SPLITS)
    check(split == read(ROOT / 'knowledge/p1/split_manifest.json')
          and split['base_manifest'] == digest(BASE / 'manifest.json')
          and freeze['features'] == meta['features'] and freeze['plan_id'] == PLAN, 'Version mismatch')
    rows = np.load(BASE / 'rows.npy', allow_pickle=False)
    roles = np.load(SPLITS / 's2a.npy', allow_pickle=False)
    ids = np.flatnonzero(roles == VALIDATION)
    check(np.all(rows['day'][ids] == 3) and len(ids) == 362075
          and rows['y'][ids].sum() == 71907, 'Unexpected validation partition')
    train = np.flatnonzero(roles == TRAIN)
    shared = np.isin(rows['group'][train], rows['group'][ids])
    return freeze, meta, rows, ids, np.unique(rows['group'][train][shared])


def load_predictions(folder, freeze, rows, ids):
    run = freeze['runs'][PLAN]
    manifest = folder / 'complete.json'
    check(digest(manifest) == run['manifests'][1], 'Wrong validation run')
    path = folder / 'predictions.npz'
    check(digest(path) == read(manifest)['hashes'][path.name], 'Predictions checksum mismatch')
    with np.load(path, allow_pickle=False) as pred:
        selected, scores = validate(pred, ids, rows['y'][ids], freeze['policy'])
    check(len(selected) == 1805 and rows['y'][selected].sum() == 218, 'Frozen cohort mismatch')
    return selected, scores


def build(folder, out):
    freeze, meta, rows, ids, shared = prepare()
    run = freeze['runs'][PLAN]
    if folder is None:
        folder = ROOT / 'results/p1/main' / freeze['identity'] / PLAN / 'validation' / run['validation']
    selected, scores = load_predictions(folder, freeze, rows, ids)
    pilot = partition(rows['group'][selected])
    vectors = features(rows, selected.tolist(), meta)
    out.mkdir(parents=True, exist_ok=False)
    stats = {}
    shared_set = set(shared.tolist())
    for name, mask in [('pilot', pilot), ('main', ~pilot)]:
        cohort = selected[mask]
        stats[name] = dict(n=len(cohort), attacks=int(rows['y'][cohort].sum()),
                           shared_train_rows=int(np.isin(rows['group'][cohort], shared).sum()))
        with (out / (name + '.jsonl')).open('wb') as inputs, (out / (name + '.private.jsonl')).open('wb') as truth:
            for i, score in zip(cohort, scores[mask], strict=True):
                key = f's2a-val-{i}'
                public = dict(sample_id=key, flow=vectors[i])
                private = dict(sample_id=key, y=int(rows[i]['y']), p_attack=float(score),
                               shared_train=int(rows[i]['group']) in shared_set)
                for stream, obj in [(inputs, public), (truth, private)]:
                    stream.write((json.dumps(obj, allow_nan=False) + '\n').encode())
    write_json(out / 'manifest.json', dict(version='a3-v1', plan=PLAN, role='validation',
               seed=SEED, validation_n=len(ids), attacks=int(rows['y'][ids].sum()),
               deferred=len(selected), deferred_attacks=int(rows['y'][selected].sum()),
               cohorts=stats, freeze=digest(FREEZE), validation_run=run['validation'],
               complete_sha256=run['manifests'][1], split=digest(SPLITS / 's2a.npy'),
               code=digest(Path(__file__)), hashes={p.name: digest(p) for p in sorted(out.iterdir())}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation-dir', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT / 'results/p3/a3-v1')
    args = parser.parse_args()
    build(args.validation_dir, args.out)
