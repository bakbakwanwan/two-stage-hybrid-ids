"""Append-only attempts with a final checksum manifest. Caller owns the batch lock."""
import json
import os
import threading
import time
import traceback
import warnings
from datetime import datetime, timezone
from uuid import uuid4

import psutil

from .prepare import digest


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def publish(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_bytes((json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode())
    os.replace(temp, path)


def valid(folder):
    try:
        doc = read(folder / 'complete.json')
        if 'run.json' not in doc['hashes'] or not all(
                (folder / name).name == name and digest(folder / name) == expected
                for name, expected in doc['hashes'].items()):
            return False
        record = read(folder / 'run.json')
        return (record['status'] == 'complete' and 'input_run' in record
                and record['run_id'] == folder.name and 'details' in record)
    except (ValueError, KeyError, OSError, TypeError, AttributeError):
        return False


def latest(directory, parent=None):
    """A new upstream attempt invalidates all of its downstream work."""
    if directory.exists():
        for folder in sorted(directory.iterdir(), reverse=True):
            if folder.is_dir() and valid(folder) and read(folder / 'run.json')['input_run'] == parent:
                return folder
    return None


def resume_epoch(directory):
    if directory.exists():
        for attempt in sorted(directory.iterdir(), reverse=True):
            try:
                meta = read(attempt / 'progress.json')
                path = attempt / meta['checkpoint']
                if path.parent == attempt and digest(path) == meta['sha256']:
                    return path
            except (ValueError, OSError, KeyError, TypeError):
                continue
    return None


class Resources:
    def __init__(self, gpu):
        self.gpu = gpu
        self.stop = threading.Event()
        self.process = psutil.Process()
        self.peak = 0

    def sample(self):
        self.peak = max(self.peak, self.process.memory_info().rss)

    def monitor(self):
        while not self.stop.wait(0.1):
            self.sample()

    def __enter__(self):
        if self.gpu:
            import torch
            torch.cuda.reset_peak_memory_stats()
        self.sample()
        self.thread = threading.Thread(target=self.monitor, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
        self.sample()
        if self.gpu:
            import torch
            self.vram = torch.cuda.max_memory_allocated()
        else:
            self.vram = None


def execute(directory, task, action, parent=None, gpu=False):
    cached = latest(directory, parent)
    if cached:
        return cached
    prior = sorted(p.name for p in directory.iterdir() if p.is_dir()) if directory.exists() else []
    now = datetime.now(timezone.utc)
    folder = directory / (now.strftime('%Y%m%dT%H%M%S%fZ-') + uuid4().hex[:10])
    folder.mkdir(parents=True)
    record = dict(task=task, run_id=folder.name, parent_run_id=prior[-1] if prior else None,
                  input_run=parent, started=now.isoformat(), status='running')
    publish(folder / 'run.json', record)
    print(directory.parent.name, directory.name, folder.name, flush=True)
    start = time.perf_counter()
    try:
        with warnings.catch_warnings(record=True) as messages, Resources(gpu) as resources:
            warnings.simplefilter('once')
            details = action(folder)
        record.update(status='complete', details=details,
                      warnings=sorted({str(m.message) for m in messages}),
                      peak_rss_bytes=resources.peak, peak_cuda_allocated_bytes=resources.vram,
                      elapsed_s=time.perf_counter()-start)
        publish(folder / 'run.json', record)
        publish(folder / 'complete.json', {'hashes': {f.name: digest(f) for f in sorted(folder.iterdir())}})
    except BaseException as exc:
        record.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                      error_type=type(exc).__name__, traceback=traceback.format_exc(),
                      elapsed_s=time.perf_counter()-start)
        publish(folder / 'run.json', record)
        raise
    return folder
