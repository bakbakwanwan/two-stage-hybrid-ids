"""Keep source order and the original 82 double-precision features."""
import csv
import hashlib
from zipfile import ZipFile
from pathlib import Path
import shutil
import numpy as np
from ..common import ROOT, CACHE, DATASET, FIELDS, check, digest
from ..deep_guard.files import download
from .split import stratify

DAYS = 'monday tuesday wednesday thursday friday'.split()
RAW = ROOT/'data/raw'
SIZES = {'stratified':[1097726,274432,343040], 'chronological':[1190339,362075,547557]}

def fetch():
    archive = RAW/'CICIDS2017_improved.zip'
    download(DATASET['source'], archive, DATASET['archive_sha256'])
    with ZipFile(archive) as z:
        for name in DATASET['sha256']:
            item, = [s for s in z.namelist() if Path(s).name.lower()==name and '__MACOSX' not in s]
            with z.open(item) as src, (RAW/name).open('wb') as dst:
                shutil.copyfileobj(src, dst)

def prepare():
    CACHE.mkdir(exist_ok=True)
    x = np.lib.format.open_memmap(CACHE/'features.npy','w+',dtype='<f8',shape=(2099971,82))
    groups, conflicts, labels, days, attempted = {},set(),[],[],[]
    for day,name in enumerate(DAYS):
        path = RAW/(name+'.csv')
        check(digest(path)==DATASET['sha256'][path.name],path.name)
        with path.open(encoding='utf-8-sig',newline='') as f:
            reader = csv.reader(f)
            header = next(reader)
            check(tuple(header[6:7]+header[8:-2])==FIELDS,'Feature order')
            for i,row in enumerate(reader,1):
                check(int(row[0])==i,'Source order')
                values = np.array([float(v or 'nan') or 0.0 for v in row[6:7]+row[8:-2]],dtype='<f8')
                if not np.isfinite(values).all():
                    continue
                attempt = int(row[-1]) != -1
                check(attempt==row[-2].endswith(' - Attempted'),'Attempted tag')
                label = int(not attempt and row[-2]!='BENIGN')
                idx = len(labels)
                x[idx] = values
                labels.append(label)
                days.append(day)
                attempted.append(attempt)
                first = groups.setdefault(hashlib.sha256(values.tobytes()).digest(),idx)
                if labels[first]!=label:
                    conflicts.add(first)
    x.flush()
    y = np.asarray(labels,dtype='u1')
    check(np.bincount(y).tolist()==[1594540,505431] and sum(attempted)==11979,'Class totals')
    keep = np.zeros(len(y),bool)
    keep[list(groups.values())] = True
    keep[list(conflicts)] = False
    splits = dict(stratified=stratify(y,keep,42),chronological=np.array([1,1,1,2,3])[days])
    for key,role in splits.items():
        check(np.bincount(role)[1:].tolist()==SIZES[key],key)
    np.savez(CACHE/'splits.npz', y=y, attempted=attempted, **splits)

def load(split):
    with np.load(CACHE/'splits.npz') as f:
        return np.load(CACHE/'features.npy',mmap_mode='r'), f['y'], f['attempted'], f[split]
