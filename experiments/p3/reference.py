"""Build a reusable 4-shot and benign ECDF reference from S2-A Train."""
import argparse
import csv
from pathlib import Path

import numpy as np
import sklearn
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits

from experiments.p0.audit import RAW, ROOT
from experiments.p1.prepare import BASE, DAYS, check, digest, verify, write_json
from experiments.p1.splits import SPLITS, TRAIN, VALIDATION
from experiments.p1_ext.splits import FAMILIES
from .domain import FIELDS, FREEZE, MIN_REFERENCE, fit_reference
from .sampling import SEED, read

REF = ROOT / 'results/p3/a4-reference-v1'
FAMILY = {name: group for group, names in FAMILIES.items() for name in names}


def load_train():
    meta = verify(BASE)
    split = read(SPLITS / 'manifest.json')
    check(split == read(ROOT / 'knowledge/p1/split_manifest.json')
          and split['base_manifest'] == digest(BASE / 'manifest.json')
          and split['hashes']['s2a.npy'] == digest(SPLITS / 's2a.npy')
          and tuple(meta['features']) == FIELDS, 'P1 version mismatch')
    roles = np.load(SPLITS / 's2a.npy', allow_pickle=False)
    rows = np.load(BASE / 'rows.npy', allow_pickle=False)
    ids = np.flatnonzero(roles == TRAIN)
    train = rows[ids]
    check(len(ids) == 1190339 and set(train['day']) == {0, 1, 2}, 'Unexpected S2-A Train')
    values = np.empty((len(ids), len(FIELDS)))
    for day in range(3):
        path = RAW / (DAYS[day] + '.csv')
        check(digest(path) == meta['raw_sha256'][path.name], 'Train CSV checksum')
        positions = iter(np.flatnonzero(train['day'] == day))
        pos = next(positions)
        with path.open(encoding='utf-8-sig', newline='') as stream:
            header = next(csv.reader(stream))
            check(tuple(header[6:7] + header[8:-2]) == FIELDS, 'Train schema')
            for number, line in enumerate(stream, 1):
                if number != train['id'][pos]:
                    continue
                row = next(csv.reader([line]))
                check(int(row[0]) == number and len(row) == len(header), 'Train row alignment')
                values[pos] = row[6:7] + row[8:-2]
                pos = next(positions, None)
                if pos is None:
                    break
            check(pos is None, 'Missing Train rows')
    check(np.isfinite(values).all(), 'Nonfinite Train')
    return values, train, ids, meta['sources'], np.unique(rows['group'][roles == VALIDATION])


def candidates(train, blocked):
    groups = train['group']
    conflicts = np.intersect1d(groups[train['y'] == 0], groups[train['y'] == 1])
    keep = np.flatnonzero((train['category'] == -1) &
                          ~np.isin(groups, np.union1d(conflicts, blocked)))
    return np.sort(keep[np.unique(groups[keep], return_index=True)[1]])


def distances_input(x):
    cols = []
    for name, v in zip(FIELDS, x.T, strict=True):
        if np.min(v) == np.max(v):
            continue
        if name == 'Protocol':
            cols.extend((v == value).astype(float) for value in np.unique(v))
        elif np.all((v == 0) | (v == 1)):
            cols.append(v)
        else:
            if np.any(v < 0):
                cols.append((v < 0).astype(float))
            log = np.log1p(np.maximum(v, 0))
            q1, median, q3 = np.percentile(log, [25, 50, 75])
            cols.append((log - median) / (q3 - q1 or 1.0))
    check(bool(cols), 'No varying candidate features')
    return np.column_stack(cols)


def select(x, train, ids, sources, blocked):
    keep = candidates(train, blocked)
    matrix = distances_input(x[keep])
    chosen = []
    for label in (0, 1):
        mask = train['y'][keep] == label
        subset, data = keep[mask], matrix[mask]
        check(len(subset) >= 2, 'Need two distinct candidates per class')
        with threadpool_limits(limits=1):
            model = MiniBatchKMeans(n_clusters=2, random_state=SEED, batch_size=4096,
                                    n_init=10).fit(data)
            distances = model.transform(data)
        for cluster in (0, 1):
            members = np.flatnonzero(model.labels_ == cluster)
            check(len(members) > 0, 'Empty cluster')
            order = members[np.lexsort((ids[subset[members]], distances[members, cluster]))]
            near = subset[order[:32]]
            pick = near[0]
            if label and cluster:
                def family(i):
                    return FAMILY[sources[train['source'][i]]]
                pick = next((i for i in near if family(i) != family(chosen[-1])), pick)
            chosen.append(pick)
    return [dict(row_id=int(ids[i]), y=int(train['y'][i]),
                 flow=dict(zip(FIELDS, x[i].tolist(), strict=True)))
            for i in (chosen[0], chosen[2], chosen[1], chosen[3])]


def build(out):
    check(not out.exists(), 'Reference already exists')
    x, train, ids, sources, blocked = load_train()
    demos = select(x, train, ids, sources, blocked)
    tables = fit_reference(x[(train['y'] == 0) & (train['category'] == -1)])
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'examples.json', demos)
    np.savez(out / 'ecdf.npz', **tables)
    write_json(out / 'manifest.json', dict(version='ref-v1', seed=SEED, role='s2a-train',
               freeze=digest(FREEZE), split=digest(SPLITS / 's2a.npy'), minimum=MIN_REFERENCE,
               counts={k: len(v) for k, v in tables.items()}, sklearn=sklearn.__version__,
               numpy=np.__version__, code=digest(Path(__file__)),
               domain=digest(Path(__file__).with_name('domain.py')),
               hashes={name: digest(out / name) for name in ('examples.json', 'ecdf.npz')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=REF)
    build(parser.parse_args().out)
