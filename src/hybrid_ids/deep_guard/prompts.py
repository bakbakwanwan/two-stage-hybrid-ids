import json
from ..common import ROOT, check
from .domain import clean
from .files import read
SPEC = read(ROOT / 'configs/inference.json')
LABELS = ('BENIGN', 'ATTACK', 'UNKNOWN')

def render(flow):
    prompt = dict(SPEC['prompt'], target={'features': clean(flow)})
    return [{'role':'user','content':encode(prompt)}]

def encode(obj):
    return json.dumps(obj, separators=(',', ':'), allow_nan=False)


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
