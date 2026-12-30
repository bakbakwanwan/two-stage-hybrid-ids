"""Small S2 training-only compatibility check, not a model selection run."""
import hashlib
import platform
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from lightgbm import LGBMClassifier
from rtdl_revisiting_models import FTTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from .dataset import load_partition
from .prepare import ROOT, check, digest, write_json
from .splits import SPLITS


def transformer(x, y, probe):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(42)
    torch.set_num_threads(1)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    model = FTTransformer(n_cont_features=x.shape[1], cat_cardinalities=[], d_out=1,
                          **FTTransformer.get_default_kwargs(n_blocks=1)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    inputs, targets, test = [torch.as_tensor(a, dtype=torch.float32, device=device) for a in (x, y, probe)]
    model.train()
    for batch, labels in zip(inputs.split(128), targets.split(128)):
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(batch, None).flatten(), labels)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        probs = torch.cat([model(b, None).flatten().sigmoid() for b in test.split(128)]).cpu().numpy()
    return probs, dict(device=torch.cuda.get_device_name() if device == 'cuda' else device,
                       peak_allocated_bytes=torch.cuda.max_memory_allocated() if device == 'cuda' else None)


def main():
    features, labels, ids = load_partition('s2a', 'train', sample_size=9216)
    train, probe = train_test_split(np.arange(len(labels)), test_size=1024, random_state=42, stratify=labels)
    x, y, z = features[train], labels[train], features[probe]
    scaler = StandardScaler().fit(x)
    scaled, scaled_probe = scaler.transform(x), scaler.transform(z)
    models = {
        'LightGBM': LGBMClassifier(n_estimators=50, n_jobs=1, verbosity=-1, random_state=42),
        'XGBoost': XGBClassifier(n_estimators=50, n_jobs=1, random_state=42),
        'RandomForest': RandomForestClassifier(n_estimators=50, n_jobs=1, random_state=42),
        'DecisionTree': DecisionTreeClassifier(random_state=42),
        'LogisticRegression': LogisticRegression(max_iter=2000, random_state=42),
        'FT-Transformer': None,
    }
    results = {}
    with threadpool_limits(limits=1):
        for name, model in models.items():
            start = time.perf_counter()
            info = dict(device='CPU')
            if model is None:
                scores, info = transformer(scaled, y, scaled_probe)
            else:
                a, b = (scaled, scaled_probe) if name == 'LogisticRegression' else (x, z)
                model.fit(a, y)
                check(model.classes_.tolist() == [0, 1], 'Class mapping')
                scores = model.predict_proba(b)[:, 1]
            check(scores.shape == (len(probe),) and np.all((scores >= 0) & (scores <= 1)), name)
            results[name] = dict(info, valid_scores=len(scores), seconds=time.perf_counter()-start)
            print(name, results[name], flush=True)
    packages = ['numpy', 'scikit-learn', 'torch', 'xgboost', 'lightgbm', 'rtdl-revisiting-models']
    output = ROOT / 'results/p1' / time.strftime('pilot-%Y%m%d-%H%M%S')
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'pilot.json', dict(scope='s2a train only', split=digest(SPLITS / 'manifest.json'),
               code=digest(Path(__file__)), python=platform.python_version(), results=results,
               versions={p: version(p) for p in packages}, train=np.bincount(y).tolist(),
               probe=np.bincount(labels[probe]).tolist(), ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest()))


if __name__ == '__main__':
    main()
