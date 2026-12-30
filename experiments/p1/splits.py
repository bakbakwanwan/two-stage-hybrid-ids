"""Freeze role vectors aligned with d1-v1/rows.npy. No fitting or scoring."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.p1.prepare import BASE, DATA, check, digest, verify, write_json

SPLITS = DATA / 'splits-v1'
TRAIN, VALIDATION, TEST = 1, 2, 3
ROLES = ['excluded', 'train', 'validation', 'test']


def representatives(rows):
    group = rows['group']
    first = group == np.arange(len(rows))
    mixed = rows['y'] != rows['y'][group]
    first[group[mixed]] = False
    pure = first.copy()
    pure[group[rows['source'] != rows['source'][group]]] = False
    return first, pure


def stratify(y, eligible, seed):
    """Independently permute each class. Round each 20% reservation upward."""
    rng = np.random.Generator(np.random.PCG64(seed))
    role = np.zeros(len(y), dtype=np.uint8)
    for label in (0, 1):
        idx = np.flatnonzero(eligible & (y == label))
        rng.shuffle(idx)
        n_test = (len(idx) + 4) // 5
        n_val = (len(idx) - n_test + 4) // 5
        role[idx[:n_test]] = TEST
        role[idx[n_test:n_test+n_val]] = VALIDATION
        role[idx[n_test+n_val:]] = TRAIN
    return role


def temporal(rows):
    role = np.array([1, 1, 1, 2, 3], dtype=np.uint8)[rows['day']]
    return role, role == role[rows['group']]


def summary(rows, role):
    counts = np.bincount(role * 2 + rows['y'], minlength=8).reshape(4, 2)
    check(np.all(counts[1:] > 0), 'Missing class')
    return {r: counts[k].tolist() for k, r in enumerate(ROLES)}


def build(out, meta):
    rows = np.load(BASE / 'rows.npy', allow_pickle=False)
    iid, pure = representatives(rows)
    check(iid.sum() == 1715198 and rows['y'][iid].sum() == 282293, 'IID cohort drift')
    check(pure.sum() == 1715086 and rows['y'][pure].sum() == 282196, 'S3 cohort drift')
    positions = np.arange(len(rows))
    check(np.all(rows['group'] <= positions), 'Invalid representative')
    check(np.all(rows['group'][iid] == positions[iid]), 'Repeated IID key')
    folds = {}

    def save(name, role, seed=None, held=None):
        # Sensitivity cohort is a subset with exactly the same assignments.
        sensitivity = np.where(rows['category'] == -1, role, 0)
        folds[name] = dict(seed=seed, held_out=held, d1=summary(rows, role),
                           without_attempted=summary(rows, sensitivity))
        np.save(out / (name + '.npy'), role, allow_pickle=False)

    for seed in range(42, 72):
        role = stratify(rows['y'], iid, seed)
        check(np.array_equal(role > 0, iid), 'S1 membership')
        save(f's1a-{seed}', role, seed)
    role, novel = temporal(rows)
    check(np.all(role[:-1] <= role[1:]), 'Time order')
    check(np.all(role[rows['group'][~novel]] < role[~novel]), 'Invalid novelty mask')
    save('s2a', role)
    save('s2a-new', np.where(novel, role, 0))
    check(folds['s2a-new']['d1']['test'] == [255151, 178617], 'Temporal cohort drift')
    for code, name in enumerate(meta['sources']):
        if name == 'BENIGN':
            continue
        held = rows['source'] == code
        role = stratify(rows['y'], pure & ~held, 42)
        role[pure & held] = TEST
        development = (role == TRAIN) | (role == VALIDATION)
        blocked = np.zeros(len(rows), dtype=bool)
        blocked[rows['group'][held]] = True
        check(not np.any(development & blocked), 'Held source leakage')
        check(np.array_equal(role > 0, pure), 'S3 membership')
        fold = f's3-{code:02d}'
        save(fold, role, 42, name)
        support = int(rows['y'][held & pure].sum())
        check(support > 0, name)
        folds[fold].update(unseen_attack=support, held_attempted=int(np.sum(held & pure & (rows['category'] >= 0))))
    check(len(folds) == 47, 'Missing folds')
    with (out / 'counts.csv').open('w', encoding='utf8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['split', 'held_out', 'unseen_attack', 'held_attempted', 'policy', 'role', 'benign', 'attack'])
        for name, info in folds.items():
            for policy in ['d1', 'without_attempted']:
                for role_name, counts in info[policy].items():
                    writer.writerow([name, info['held_out'], info.get('unseen_attack'), info.get('held_attempted'),
                                     policy, role_name, *counts])
    write_json(out / 'manifest.json', dict(version=SPLITS.name, roles=ROLES, classes=['BENIGN', 'ATTACK'],
        base_manifest=digest(BASE / 'manifest.json'), code_sha256=digest(Path(__file__)),
        numpy=np.__version__, folds=folds, hashes={p.name: digest(p) for p in sorted(out.iterdir())}))


def main():
    meta = verify(BASE)
    if not SPLITS.exists():
        with TemporaryDirectory(dir=DATA) as tmp:
            stage = Path(tmp) / SPLITS.name
            stage.mkdir()
            build(stage, meta)
            verify(stage)
            stage.rename(SPLITS)
    info = verify(SPLITS)
    check(info['base_manifest'] == digest(BASE / 'manifest.json'), 'Base changed')
    check(info['code_sha256'] == digest(Path(__file__)), 'Existing split version uses different code')
    print(len(info['folds']), 'verified role vectors')


if __name__ == '__main__':
    main()
