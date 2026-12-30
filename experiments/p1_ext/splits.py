"""Independent P1 extension vectors, aligned to the frozen D1 rows."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.p0.audit import inputs
from experiments.p1.prepare import BASE, DATA, DAYS, check, digest, verify, write_json
from experiments.p1.splits import SPLITS, TEST, ROLES, representatives, stratify, summary

OUT = DATA / 'splits-ext-v1'
IDLE_US = 30_000_000
FAMILIES = {
    'brute': ['FTP-Patator', 'SSH-Patator'],
    'dos': ['DoS GoldenEye', 'DoS Hulk', 'DoS Slowhttptest', 'DoS Slowloris'],
    'ddos': ['DDoS'],
    'scanning': ['Infiltration - Portscan', 'Portscan'],
    'web': ['Web Attack - Brute Force', 'Web Attack - SQL Injection', 'Web Attack - XSS'],
    'botnet': ['Botnet'],
    'infiltration': ['Infiltration'],
    'heartbleed': ['Heartbleed'],
}


def raw_rows(rows, meta, days):
    for day, path in enumerate(sorted(inputs(), key=lambda p: DAYS.index(p.stem))):
        if day not in days:
            continue
        check(digest(path) == meta['raw_sha256'][path.name], 'Raw data drift')
        ids = np.flatnonzero(rows['day'] == day)
        with path.open(encoding='utf-8-sig', newline='') as f:
            header = next(csv.reader(f))
            check(header[6:7] + header[8:-2] == meta['features'], 'Feature mismatch')
            pos = 0
            for number, line in enumerate(f, 1):
                if pos < len(ids) and number == rows['id'][ids[pos]]:
                    yield ids[pos], line
                    pos += 1
            check(pos == len(ids), 'Missing D1 rows')


def timing(rows, meta):
    start = np.empty(len(rows), dtype='datetime64[us]')
    duration = np.empty(len(rows), dtype=np.int64)
    connection = np.empty(len(rows), dtype=np.int32)
    keys = {}
    for i, line in raw_rows(rows, meta, range(5)):
        num, _, a, ap, b, bp, proto, stamp, length, _ = line.split(',', 9)
        check(int(num) == rows['id'][i], 'Timestamp alignment')
        start[i], duration[i] = stamp, int(length)
        left, right = sorted(((a, ap), (b, bp)))
        connection[i] = keys.setdefault((left, right, proto), len(keys))
    check(np.all(duration >= 0), 'Negative flow duration')
    return start.view('i8'), duration, connection


def sessions(start, duration, connection):
    """Merge overlapping or consecutive bidirectional flows before splitting."""
    ids = np.empty(len(start), dtype=np.int32)
    last, first, end = None, None, 0
    for i in np.lexsort((start, connection)):
        if connection[i] != last or start[i] > end + IDLE_US:
            last, first, end = connection[i], i, start[i]
        end = max(end, start[i] + duration[i])
        ids[i] = first
    return ids


def within_type(rows, start, duration, connection):
    # Attempted belongs to the normal stratum, consistent with D1.
    strata = np.where(rows['y'], rows['source'].astype(int), -1)
    role = np.zeros(len(rows), dtype='u1')
    cuts = {}
    for code in np.unique(strata):
        idx = np.flatnonzero(strata == code)
        t = start[idx]
        edges = np.sort(t)[[3*len(t)//5, 4*len(t)//5]]
        cuts[str(int(code))] = edges.tolist()
        part = np.searchsorted(edges, t, side='right') + 1
        crossing = part != np.searchsorted(edges, t + duration[idx], side='right') + 1
        role[idx] = np.where(crossing, 0, part)
    # Discard a session in full if it straddles a cut or receives conflicting roles.
    sid = sessions(start, duration, connection)
    bad = np.zeros(len(rows), bool)
    bad[sid[(role == 0) | (role != role[sid])]] = True
    role[bad[sid]] = 0
    check(np.array_equal(role, role[sid]), 'Session leakage')
    return role, cuts


def new_keys(rows, role):
    first = np.full(len(rows), 4, dtype='u1')
    np.minimum.at(first, rows['group'], np.where(role, role, 4))
    return np.where(role == first[rows['group']], role, 0)


def family_fold(rows, pure, codes):
    held = np.isin(rows['source'], codes)
    role = stratify(rows['y'], pure & ~held, 42)
    role[pure & held] = TEST
    check(np.isin(role[rows['group'][held]], [0, TEST]).all(), 'Held key leakage')
    check(np.array_equal(role > 0, pure), 'S3 cohort drift')
    return role


def build(out, meta):
    rows = np.load(BASE / 'rows.npy')
    folds = {}

    def save(name, role, **extra):
        folds[name] = dict(d1=summary(rows, role),
                           without_attempted=summary(rows, np.where(rows['category'] == -1, role, 0)),
                           **extra)
        np.save(out / (name + '.npy'), role)

    e1 = np.array([1, 1, 2, 3, 0], dtype='u1')[rows['day']]
    save('s2c-e1', e1)
    save('s2c-e1-new', new_keys(rows, e1))
    role, cuts = within_type(rows, *timing(rows, meta))
    support = {label: np.bincount(role[(rows['source'] == i) & (rows['y'] == 1)],
                                  minlength=4).tolist()
               for i, label in enumerate(meta['sources']) if label != 'BENIGN'}
    save('s2b', role, cuts_us=cuts, idle_us=IDLE_US, attack_support=support)
    save('s2b-new', new_keys(rows, role))
    _, pure = representatives(rows)
    check(sorted(sum(FAMILIES.values(), [])) == sorted(set(meta['sources']) - {'BENIGN'}),
          'Incomplete or overlapping family map')
    for family, labels in FAMILIES.items():
        codes = [meta['sources'].index(label) for label in labels]
        role = family_fold(rows, pure, codes)
        if len(codes) == 1:
            original = np.load(SPLITS / f's3-{codes[0]:02d}.npy')
            check(np.array_equal(role, original), 'Singleton S3 drift')
        held = pure & np.isin(rows['source'], codes)
        save('s3b-' + family, role, held_out=labels, unseen_attack=int(rows['y'][held].sum()),
             held_attempted=int(np.sum(held & (rows['category'] >= 0))))
    with (out / 'counts.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['split', 'role', 'benign', 'attack'])
        for name, fold in folds.items():
            for r in ROLES:
                writer.writerow([name, r, *fold['d1'][r]])
    write_json(out / 'manifest.json', dict(version=OUT.name, folds=folds, aliases={'s2c-e2': 's2a'},
               base=digest(BASE / 'manifest.json'), code=digest(Path(__file__)),
               hashes={p.name: digest(p) for p in sorted(out.iterdir())}))


def prepare(meta):
    if not OUT.exists():
        with TemporaryDirectory(dir=DATA) as tmp:
            stage = Path(tmp) / OUT.name
            stage.mkdir()
            build(stage, meta)
            verify(stage)
            stage.rename(OUT)
    info = verify(OUT)
    check(info['base'] == digest(BASE / 'manifest.json') and info['code'] == digest(Path(__file__)),
          'Extension version changed')
    return info


if __name__ == '__main__':
    verify(SPLITS)
    print(len(prepare(verify(BASE))['folds']), 'verified extension vectors')
