"""Build immutable row metadata and D1 label delta for the audited release."""
import csv
import hashlib
import json
import math
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.p0.audit import ROOT, REPORT, inputs, digest
from experiments.p0.dry_run import SUFFIX, load_rules, timestamp

DATA = ROOT / 'data/processed/cicids2017'
BASE = DATA / 'd1-v1'
DAYS = 'monday tuesday wednesday thursday friday'.split()
DTYPE = [('day', 'u1'), ('id', '<u4'), ('source', 'u1'), ('category', 'i1'),
         ('y', 'u1'), ('group', '<u4')]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, obj):
    path.write_bytes((json.dumps(obj, indent=2, ensure_ascii=False) + '\n').encode())


def verify(folder):
    info = json.loads((folder / 'manifest.json').read_text(encoding='utf8'))
    for name, expected in info['hashes'].items():
        check(digest(folder / name) == expected, f'Hash mismatch: {name}')
    return info


def feature_key(row):
    values = [float(x or 'nan') or 0.0 for x in row[6:7] + row[8:-2]]
    if not all(map(math.isfinite, values)):
        return None
    return hashlib.sha256(struct.pack('<82d', *values)).digest()


def build(out):
    audit_file = REPORT / 'dry_run_manifest.json'
    audit = json.loads(audit_file.read_text(encoding='utf8'))
    for name, expected in audit['hashes'].items():
        check(digest(ROOT / name) == expected, f'P0 drift: {name}')
    inventory = json.loads((REPORT / 'inventory.json').read_text(encoding='utf8'))
    features = inventory['diagnostic_features']
    labels = sorted({label.removesuffix(SUFFIX) for f in inventory['files'].values()
                     for label, cat, n in f['labels']})
    rules = load_rules()
    rows = np.empty(inventory['counts']['valid'], dtype=DTYPE)
    files = sorted(inputs(), key=lambda p: DAYS.index(p.stem))
    groups = {}
    count = 0
    with (out / 'changes.csv').open('w', encoding='utf8', newline='') as changes, \
         (out / 'excluded.csv').open('w', encoding='utf8', newline='') as exclusions:
        delta = csv.writer(changes, lineterminator='\n')
        removed = csv.writer(exclusions, lineterminator='\n')
        delta.writerow(['sample_id', 'original_label', 'revised_label', 'attempted_category',
                        'relabel_rule_id', 'relabel_reason', 'original_attack_type',
                        'rule_version', 'source_reference', 'rule_match_status'])
        removed.writerow(['sample_id', 'reason'])
        for day, path in enumerate(files):
            print(path.name, flush=True)
            low, high = timestamp(f'2017-07-0{day+3} 00:00:00'), timestamp(f'2017-07-0{day+4} 00:00:00')
            with path.open(encoding='utf-8-sig', newline='') as f:
                reader = csv.reader(f)
                header = next(reader)
                check(header[6:7] + header[8:-2] == features, 'Unexpected features')
                for i, row in enumerate(reader, 1):
                    sid = f'{path.name}:{i}'
                    check(int(row[0]) == i and len(row) == len(header), sid)
                    ns = timestamp(row[7])
                    check(low <= ns < high, f'Timestamp out of day: {sid}')
                    label, cat = row[-2], int(row[-1])
                    source = label.removesuffix(SUFFIX)
                    check((cat != -1) == label.endswith(SUFFIX), sid)
                    if cat != -1:
                        values = dict(zip(header, row))
                        hits = [rule for rule in rules if rule.matches((row[2], row[4]), ns, values)]
                        check(hits and hits[-1].tag == (source, cat), sid)
                        delta.writerow([sid, label, 0, cat, hits[-1].id, 'explicit_attempted_to_benign',
                                        source, audit['config']['notebook_commit'],
                                        'Dataset_Download.html', 'verified'])
                    key = feature_key(row)
                    if key is None:
                        removed.writerow([sid, 'nonfinite'])
                        continue
                    rows[count] = (day, i, labels.index(source), cat, label != 'BENIGN' and cat == -1,
                                   groups.setdefault(key, count))
                    count += 1
    check(count == len(rows) and np.sum(rows['category'] >= 0) == 11979, 'Row count drift')
    check(np.bincount(rows['y']).tolist() == [1594540, 505431], 'Class drift')
    np.save(out / 'rows.npy', rows, allow_pickle=False)
    write_json(out / 'manifest.json', dict(
        version=BASE.name, sources=labels, files=[p.name for p in files], features=features,
        raw_sha256=audit['config']['sha256'], p0_sha256=digest(audit_file),
        code_sha256=digest(Path(__file__)), rows=count, unique_keys=len(groups),
        hashes={p.name: digest(p) for p in sorted(out.iterdir())}))


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    if BASE.exists():
        info = verify(BASE)
        check(info['code_sha256'] == digest(Path(__file__)), 'Version already built by different code')
        check(info['p0_sha256'] == digest(REPORT / 'dry_run_manifest.json'), 'P0 changed')
        list(inputs())
        return
    with TemporaryDirectory(dir=DATA) as tmp:
        stage = Path(tmp) / BASE.name
        stage.mkdir()
        build(stage)
        verify(stage)
        stage.rename(BASE)


if __name__ == '__main__':
    main()
