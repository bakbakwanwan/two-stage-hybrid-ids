"""Compare explicit release tags with Attempted branches. Never write labels."""
import csv
import json
import operator
import re
from collections import Counter, defaultdict
from datetime import datetime
from itertools import product
from pathlib import Path

from .audit import CONFIG, REPORT, digest, inputs

MATRIX = REPORT / 'attempted_rule_matrix.csv'
SUFFIX = ' - Attempted'
FIELD = {'sp': 'Src Port', 'dp': 'Dst Port', 'F': 'Total Length of Fwd Packet',
         'B': 'Total Length of Bwd Packet', 'duration': 'Flow Duration',
         'nf': 'Total Fwd Packet', 'nb': 'Total Bwd packets'}
OPS = {'>': operator.gt, '<': operator.lt, '>=': operator.ge, '<=': operator.le}


def compile_filter(term):
    key, op, values = re.fullmatch(r'(\w+)([!<>=]+)([0-9,]+)', term).groups()
    name = FIELD[key]
    numbers = tuple(map(int, values.split(',')))
    if op in ('!', '='):
        return lambda row: (int(row[name]) in numbers) == (op == '=')
    value, = numbers
    return lambda row: OPS[op](int(row[name]), value)


class Rule:
    def __init__(self, spec):
        self.id = spec['rule_id']
        self.tag = (spec['attack_type'], int(spec['category']))
        self.pairs = set(product(spec['src'].split('|'), spec['dst'].split('|')))
        self.start, self.end = int(spec['start_ns']), int(spec['end_ns'])
        terms = spec['implementation_condition'].split()
        self.filters = [compile_filter(t) for t in terms if t != 'window_only']

    def matches(self, pair, ns, row):
        return (pair in self.pairs and self.start <= ns <= self.end
                and all(test(row) for test in self.filters))


def load_rules():
    with MATRIX.open(encoding='utf-8-sig', newline='') as f:
        return [Rule(r) for r in csv.DictReader(f) if r['applicability'] == 'Conditional']


def timestamp(value):
    delta = datetime.fromisoformat(value) - datetime(1970, 1, 1)
    return ((delta.days * 86400 + delta.seconds) * 1000000 + delta.microseconds) * 1000


def explicit(label, category, known):
    if not label or not category:
        return 'review'
    if category == '-1' and not label.endswith(SUFFIX):
        if label == 'BENIGN':
            return 'benign'
        if label in {'Portscan', 'Infiltration - Portscan'} or any(k[0] == label for k in known):
            return 'attack'
        return 'review'
    if label.endswith(SUFFIX) and category in '0123456' and len(category) == 1:
        if (label.removesuffix(SUFFIX), int(category)) in known:
            return 'candidate'
    return 'review'


def dry_run():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if cfg['policy'] != 'dry-run':
        raise ValueError('Only dry-run is supported')
    rules = load_rules()
    inventory_path = REPORT / 'inventory.json'
    inventory = json.loads(inventory_path.read_text(encoding='utf8'))
    if {k: v['sha256'] for k, v in inventory['files'].items()} != cfg['sha256']:
        raise ValueError('Re-run inventory for this release')
    by_pair = defaultdict(list)
    known = {r.tag for r in rules}
    for rule in rules:
        for pair in rule.pairs:
            by_pair[pair].append(rule)
    by_type = defaultdict(Counter)
    raw, last, confirmed, overlaps, status = (Counter() for _ in range(5))
    examples = {}
    categories = Counter()
    missing_metadata = Counter()
    for path in inputs():
        with path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.reader(f)
            columns = next(reader)
            indices = [columns.index(k) for k in FIELD.values()]
            for row in reader:
                if not all(row[:8]):
                    missing_metadata[path.name] += 1
                label, cat = row[-2:]
                kind = explicit(label, cat, known)
                attack = label.removesuffix(SUFFIX)
                by_type[attack][kind] += 1
                if kind == 'candidate':
                    categories[cat] += 1
                pair = row[2], row[4]
                hits = []
                if pair in by_pair:
                    try:
                        ns = timestamp(row[7])
                        values = dict(zip(FIELD.values(), (row[j] for j in indices)))
                        hits = [r for r in by_pair[pair] if r.matches(pair, ns, values)]
                    except (ValueError, KeyError, TypeError):
                        status['invalid_condition'] += 1
                        continue
                raw.update(r.id for r in hits)
                if len(hits) > 1:
                    overlaps['+'.join(r.id for r in hits)] += 1
                if hits:
                    # Preserve notebook assignment order for diagnostics only.
                    winner = hits[-1]
                    last[winner.id] += 1
                    if kind == 'candidate' and (attack, int(cat)) == winner.tag:
                        confirmed[winner.id] += 1
                        examples.setdefault(winner.id, path.name + ':' + row[0])
                    else:
                        status['code_only_or_mismatch'] += 1
                elif kind == 'candidate':
                    status['tag_only'] += 1
    totals = sum(by_type.values(), Counter())
    n, b, a, c = totals.total(), totals['benign'], totals['attack'], totals['candidate']
    if totals['review'] or status or sum(confirmed.values()) != c:
        raise ValueError((totals, status, confirmed))
    if b + a + c != n or sum(last.values()) != c or n != sum(v['rows'] for v in inventory['files'].values()):
        raise ValueError('Inconsistent candidate counts')
    with (REPORT / 'dry_run.csv').open('w', encoding='utf8', newline='') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow(['attack_type', 'benign', 'attack', 'explicit_attempted', 'review',
                      'if_all_attempted_attack', 'if_mapped_attack', 'if_mapped_benign'])
        for name, g in sorted(by_type.items()):
            out.writerow([name, g['benign'], g['attack'], g['candidate'], g['review'],
                          g['attack'] + g['candidate'], g['attack'], g['benign'] + g['candidate']])
    with (REPORT / 'rule_counts.csv').open('w', encoding='utf8', newline='') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow(['rule_id', 'attack_type', 'category', 'raw_matches', 'last_match',
                      'agree_with_release', 'example_file_id'])
        for r in rules:
            out.writerow([r.id, *r.tag, raw[r.id], last[r.id], confirmed[r.id], examples.get(r.id, '')])
    result = dict(config=cfg, scope='release only, no D0', rows=n, explicit=totals, overlaps=overlaps,
                  discrepancies=status, categories=categories, missing_metadata=missing_metadata,
                  all_as_attack=[b, a+c], mapped=[b+c, a], excluded=[b, a],
                  hashes={str(p.relative_to(REPORT.parents[1]).as_posix()): digest(p) for p in
                          [CONFIG, MATRIX, Path(__file__).resolve(), Path(__file__).with_name('audit.py'),
                           REPORT / 'dry_run.csv', REPORT / 'rule_counts.csv', REPORT / 'inventory.json']})
    (REPORT / 'dry_run_manifest.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    print(totals, overlaps, status)


if __name__ == '__main__':
    dry_run()
