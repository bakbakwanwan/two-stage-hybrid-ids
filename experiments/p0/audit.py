"""Read-only inventory of the pinned public release. No RUS D0 assumptions."""
import csv
import hashlib
import json
import math
import struct
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data/raw/cicids2017'
REPORT = ROOT / 'knowledge/p0'
CONFIG = ROOT / 'configs/p0/release.json'


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def inputs():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    for name, expected in cfg['sha256'].items():
        path = RAW / name
        if digest(path) != expected:
            raise ValueError(f'Unexpected release: {path}')
        yield path


def inventory():
    groups = {}
    counts = Counter()
    labels = {}
    files = {}
    bad = defaultdict(Counter)
    header = None
    for path in inputs():
        print(path.name, flush=True)
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.reader(f)
            columns = next(reader)
            if header is None:
                header = columns
                if len(header) != 91 or header[-2:] != ['Label', 'Attempted Category']:
                    raise ValueError('Unexpected schema')
                fractional = set()
                pack = struct.Struct('<82d').pack
            if columns != header:
                raise ValueError('Schema drift')
            daily = Counter()
            for i, row in enumerate(reader, 1):
                if len(row) != 91 or int(row[0]) != i:
                    raise ValueError((path, i))
                label, category = row[-2:]
                daily[label, category] += 1
                code = labels.setdefault(label, len(labels))
                values = row[6:7] + row[8:-2]
                nums = [float(x or 'nan') or 0.0 for x in values]
                if not all(map(math.isfinite, nums)):
                    counts['invalid_rows'] += 1
                    for j, v in enumerate(nums):
                        if not math.isfinite(v):
                            bad[header[6 if j == 0 else j+7]][str(v)] += 1
                    continue
                fractional.update(j for j, v in enumerate(nums) if not v.is_integer() and j not in fractional)
                key = hashlib.sha256(pack(*nums)).digest()
                mask, size = groups.get(key, (0, 0))
                bit = 1 << code
                if mask & bit:
                    counts['same_label_excess'] += 1
                if not size:
                    counts['first_valid_' + ('BENIGN' if label == 'BENIGN' else
                                             'Attempted' if label.endswith(' - Attempted') else 'attack')] += 1
                groups[key] = (mask | bit, size + 1)
            files[path.name] = dict(bytes=path.stat().st_size, sha256=digest(path), rows=i,
                                    labels=[[*key, n] for key, n in sorted(daily.items())])
    benign = 1 << labels['BENIGN']
    attempted = sum(1 << v for k, v in labels.items() if k.endswith(' - Attempted'))
    changed_groups = 0
    for mask, size in groups.values():
        counts['valid'] += size
        if size < 2:
            continue
        counts['duplicate_groups'] += 1
        counts['excess'] += size - 1
        if bool(mask & benign and mask & ~benign) != bool(mask & (benign | attempted) and mask & ~(benign | attempted)):
            changed_groups += 1
        for name, negative in [('original', None), ('all_attack', benign), ('mapped', benign | attempted)]:
            conflict = mask.bit_count() > 1 if negative is None else bool(mask & negative and mask & ~negative)
            if conflict:
                counts[name+'_conflict_groups'] += 1
                counts[name+'_conflict_rows'] += size
    counts['binary_conflict_status_changed'] = changed_groups
    schema = {k: 'text' if j in (1, 2, 4, 89) else 'datetime UTC' if j == 7 else
              'fractional' if j >= 8 and j-7 in fractional else 'integer-valued'
              for j, k in enumerate(header)}
    result = dict(files=files, schema=schema, bad=bad, counts=counts,
                  diagnostic_features=header[6:7] + header[8:-2])
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / 'inventory.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(counts, bad)


if __name__ == '__main__':
    inventory()
