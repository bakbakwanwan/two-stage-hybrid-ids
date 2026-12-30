"""Load a frozen partition or sampled subset in ascending source row order."""
import csv
from datetime import datetime

import numpy as np

from experiments.p0.audit import inputs
from .prepare import BASE, DAYS, digest, verify, check
from .splits import SPLITS, ROLES


def load_partition(split, role, *, exclude_attempted=False, sample_size=None, seed=42, include_hours=False):
    meta = verify(BASE)
    partitions = verify(SPLITS)
    check(partitions['base_manifest'] == digest(BASE / 'manifest.json'), 'Base changed')
    check(split in partitions['folds'] and role in ROLES[1:], 'Unknown split or role')
    rows = np.load(BASE / 'rows.npy', allow_pickle=False)
    selected = np.load(SPLITS / (split + '.npy'), allow_pickle=False) == ROLES.index(role)
    if exclude_attempted:
        selected &= rows['category'] == -1
    indices = np.flatnonzero(selected)
    if sample_size is not None:
        indices = np.sort(np.random.default_rng(seed).choice(indices, sample_size, replace=False))
    subset = rows[indices]
    values = np.empty((len(indices), len(meta['features'])), dtype=np.float64)
    hours = np.empty(len(indices), dtype='u1') if include_hours else None
    files = sorted(inputs(), key=lambda p: DAYS.index(p.stem))
    offset = 0
    for day, path in enumerate(files):
        check(digest(path) == meta['raw_sha256'][path.name], 'Unmatched data version')
        ids = subset['id'][subset['day'] == day]
        if not len(ids):
            continue
        targets = iter(ids.tolist())
        target = next(targets)
        with path.open(encoding='utf-8-sig', newline='') as f:
            header = next(csv.reader(f))
            check(header[6:7] + header[8:-2] == meta['features'], 'Feature mismatch')
            for i, line in enumerate(f, 1):
                if i != target:
                    continue
                row = next(csv.reader([line]))
                check(int(row[0]) == target, 'Row alignment failure')
                values[offset] = row[6:7] + row[8:-2]
                if include_hours:
                    hours[offset] = datetime.fromisoformat(row[7]).hour
                offset += 1
                target = next(targets, None)
                if target is None:
                    break
        check(target is None, 'Incomplete input')
    check(offset == len(indices), 'Incomplete selection')
    result = values, subset['y'].copy(), indices
    return (*result, hours) if include_hours else result
