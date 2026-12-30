import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/cti"
CACHE = ROOT / ".cache"
RESULTS = ROOT / "results/retrieval"
CONFIG = ROOT / "configs/stage2"


def config():
    return yaml.safe_load((CONFIG / "rag.yaml").read_text(encoding="utf8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="\n") as f:
        if path.suffix == ".jsonl":
            for row in obj:
                print(json.dumps(row, ensure_ascii=False), file=f)
        else:
            print(json.dumps(obj, ensure_ascii=False, indent=2), file=f)


def download(url, path, sha256=None):
    from shutil import copyfileobj
    from urllib.request import urlopen

    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        with urlopen(url, timeout=120) as response, tmp.open("wb") as f:
            copyfileobj(response, f)
        if sha256 and digest(tmp) != sha256:
            raise ValueError(f"Checksum mismatch: {url}")
        tmp.replace(path)
    elif sha256 and digest(path) != sha256:
        raise ValueError(f"Checksum mismatch: {path}")
