"""Export JSON messages only. No inference or private predictions are needed."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.p1.prepare import check, digest, write_json
from .domain import DomainExtractor, FREEZE, MIN_REFERENCE, clean
from .reference import REF
from .sampling import PLAN, ROOT, read

CONFIG = ROOT / 'configs/p3/a4.json'
SPEC = read(CONFIG)
LABELS = ('BENIGN', 'ATTACK', 'UNKNOWN')
MODES = ('PR0', 'PR1', 'PR2', 'PR3')


def encode(obj):
    return json.dumps(obj, separators=(',', ':'), allow_nan=False)


def render(flow, mode, examples, extractor):
    check(mode in MODES, 'Unknown A4 condition')
    domain = mode in ('PR2', 'PR3')

    def record(data):
        item = {'features': clean(data)}
        if domain:
            item['domain_features'] = extractor.transform(data)
        return item

    prompt = dict(SPEC['prompt'])
    if domain:
        prompt['domain_guide'] = SPEC['domain_guide']
    if mode in ('PR1', 'PR3'):
        check([e['y'] for e in examples] == [0, 1, 0, 1], 'Expected alternating 4-shot')
        prompt['examples'] = [dict(record(e['flow']), label=LABELS[e['y']]) for e in examples]
    prompt['target'] = record(flow)
    return [{'role': 'user', 'content': encode(prompt)}]


def parse(text):
    def unique(pairs):
        check(len(pairs) == 1, 'Expected exactly one key')
        return dict(pairs)
    obj = json.loads(text, object_pairs_hook=unique)
    check(isinstance(obj, dict) and set(obj) == {'label'} and obj['label'] in LABELS,
          'Invalid label')
    return obj['label']


def resolve(text, gate, failure=None):
    """Called only after inference. OOM is fatal, other failures preserve the gate."""
    check(gate in (0, 1), 'Invalid Fast Gate label')
    if failure == 'OOM':
        raise MemoryError('Stop inference on OOM')
    check(failure in (None, 'EMPTY_RESPONSE', 'TIMEOUT', 'TRUNCATED', 'ENGINE_ERROR'),
          'Unknown failure')
    status, label = failure, None
    if not failure:
        if not isinstance(text, str) or not text.strip():
            status = 'EMPTY_RESPONSE'
        else:
            try:
                label = parse(text)
                status = 'UNKNOWN' if label == 'UNKNOWN' else 'VALID'
            except json.JSONDecodeError:
                status = 'INVALID_JSON'
            except ValueError:
                status = 'INVALID_LABEL'
    return dict(status=status, label=label, final=LABELS.index(label) if status == 'VALID' else gate)


def score(records):
    """Aggregate (truth, gate, resolved response) tuples after inference."""
    counts = dict(n=0, corrected=0, damaged=0, fn=0, fn_corrected=0,
                  errors=0, benign=0, before_fp=0, after_fp=0, unknown=0, invalid=0)
    for y, gate, result in records:
        final, status = result['final'], result['status']
        check(all(v in (0, 1) for v in (y, gate, final)), 'Non-binary decision')
        counts['n'] += 1
        counts['errors'] += int(gate != y)
        counts['corrected'] += int(gate != y and final == y)
        counts['damaged'] += int(gate == y and final != y)
        counts['fn'] += int(y == 1 and gate == 0)
        counts['fn_corrected'] += int(y == 1 and gate == 0 and final == 1)
        counts['benign'] += int(y == 0)
        counts['before_fp'] += int(y == 0 and gate == 1)
        counts['after_fp'] += int(y == 0 and final == 1)
        counts['unknown'] += int(status == 'UNKNOWN')
        counts['invalid'] += int(status not in ('UNKNOWN', 'VALID'))
    n = counts['n']
    check(n > 0, 'Empty evaluation')

    def ratio(a, b):
        return a / b if b else None

    return dict(counts=counts, net_gain=(counts['corrected'] - counts['damaged']) / n,
                fn_correction_rate=ratio(counts['fn_corrected'], counts['fn']),
                correction_rate=ratio(counts['corrected'], counts['errors']),
                damage_rate=ratio(counts['damaged'], n - counts['errors']),
                delta_fpr=ratio(counts['after_fp'] - counts['before_fp'], counts['benign']),
                unknown_rate=counts['unknown'] / n, invalid_rate=counts['invalid'] / n)


def verified(folder, meta, name):
    path = folder / name
    check(digest(path) == meta['hashes'][name], 'Checksum mismatch: ' + name)
    return path


def export(source, ref, out, cohort):
    check(cohort in ('pilot', 'main'), 'Expected A3 validation cohort')
    a3, train = (read(p / 'manifest.json') for p in (source, ref))
    check(a3['version'] == 'a3-v1' and a3['role'] == 'validation' and a3['plan'] == PLAN
          and train['version'] == 'ref-v1' and train['role'] == 's2a-train'
          and train['freeze'] == a3['freeze'] == digest(FREEZE)
          and train['split'] == a3['split'] == read(ROOT / 'knowledge/p1/split_manifest.json')['hashes']['s2a.npy']
          and train['minimum'] == MIN_REFERENCE
          and train['domain'] == digest(Path(__file__).with_name('domain.py')), 'Version mismatch')
    demos = read(verified(ref, train, 'examples.json'))
    keys = {tuple(clean(e['flow']).values()) for e in demos}
    check(len(keys) == len({e['row_id'] for e in demos}) == 4, 'Duplicate examples')
    with np.load(verified(ref, train, 'ecdf.npz'), allow_pickle=False) as data:
        extractor = DomainExtractor(dict(data))
    targets = {}
    for line in verified(source, a3, cohort + '.jsonl').read_bytes().splitlines():
        item = json.loads(line)
        key = item['sample_id']
        check(set(item) == {'sample_id', 'flow'} and key not in targets
              and key.startswith('s2a-val-') and key[8:].isdigit(), 'Invalid A3 envelope')
        target = clean(item['flow'])
        check(tuple(target.values()) not in keys, 'Example overlaps target')
        targets[key] = target
    check(len(targets) == a3['cohorts'][cohort]['n'] > 0, 'Incomplete cohort')
    out.mkdir(parents=True, exist_ok=False)
    for mode in MODES:
        with (out / (mode + '.jsonl')).open('wb') as f:
            for key, flow in targets.items():
                messages = render(flow, mode, demos, extractor)
                f.write((encode(dict(sample_id=key, messages=messages)) + '\n').encode())
    write_json(out / 'manifest.json', dict(version=SPEC['version'], cohort=cohort, n=len(targets),
               source=digest(source / 'manifest.json'), reference=digest(ref / 'manifest.json'),
               config=digest(CONFIG), code=digest(Path(__file__)), generation=SPEC['generation'],
               hashes={m: digest(out / (m + '.jsonl')) for m in MODES}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'results/p3/a3-v1')
    parser.add_argument('--reference', type=Path, default=REF)
    parser.add_argument('--cohort', choices=('pilot', 'main'), default='pilot')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    export(args.source, args.reference, args.out or ROOT / ('results/p3/a4-v1-' + args.cohort),
           args.cohort)
