"""D7: inspect headers only. Matching names do not certify feature semantics."""
import argparse
import csv
import json
import zipfile
from collections import Counter
from pathlib import Path

from .domain import FIELDS


def audit(header):
    original = [s.strip() for s in header]
    names = Counter(original)
    missing = [k for k in FIELDS if k not in names]
    duplicate = [k for k in FIELDS if names[k] > 1]
    return dict(matched=sum(names[k] == 1 for k in FIELDS), missing=missing, duplicate=duplicate,
                extra=[k for k in original if k not in FIELDS],
                indices=[original.index(k) for k in FIELDS] if not missing and not duplicate else None,
                status='semantic_review_required' if not missing and not duplicate else 'blocked')


def inspect(path):
    def one(stream):
        line = stream.readline(65537)
        if not line or len(line) > 65536:
            raise ValueError('Missing or oversized header')
        return audit(next(csv.reader([line.decode('utf-8-sig')], strict=True)))

    if path.suffix.lower() == '.zip':
        result = {}
        with zipfile.ZipFile(path) as archive:
            for entry in archive.infolist():
                if entry.filename.lower().endswith('.csv'):
                    if entry.filename in result:
                        raise ValueError('Duplicate archive entry')
                    with archive.open(entry) as f:
                        result[entry.filename] = one(f)
        if not result:
            raise ValueError('No CSV headers')
        return result
    with path.open('rb') as stream:
        return {path.name: one(stream)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    print(json.dumps(inspect(parser.parse_args().path), indent=2))
