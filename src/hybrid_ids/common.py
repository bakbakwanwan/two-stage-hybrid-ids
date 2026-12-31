from pathlib import Path
import json
import hashlib

ROOT = Path(__file__).resolve().parents[2]
DATASET = json.loads((ROOT/'configs/dataset.json').read_text())
FIELDS = tuple(DATASET['features'])
CACHE = ROOT/'.cache'

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def check(ok, message):
    if not ok:
        raise ValueError(message)
