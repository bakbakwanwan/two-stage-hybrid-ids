"""One fitted Fast Gate, with the training-fold scaler and class-1 score API."""
import random
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .prepare import check, digest

FT = 'FT-Transformer'


def estimator(name, params, seed, threads):
    if name == 'LightGBM':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**params, random_state=seed, n_jobs=threads)
    if name == 'XGBoost':
        from xgboost import XGBClassifier
        return XGBClassifier(**params, random_state=seed, n_jobs=threads)
    if name == 'RandomForest':
        return RandomForestClassifier(**params, random_state=seed, n_jobs=threads)
    if name == 'DecisionTree':
        return DecisionTreeClassifier(**params, random_state=seed)
    if name == 'LogisticRegression':
        return LogisticRegression(**params, random_state=seed)
    raise ValueError(name)


def architecture(blocks):
    from rtdl_revisiting_models import FTTransformer
    return FTTransformer.get_default_kwargs(n_blocks=blocks)


def network(width, blocks, device):
    from rtdl_revisiting_models import FTTransformer
    kwargs = architecture(blocks)
    return FTTransformer(n_cont_features=width, cat_cardinalities=[], d_out=1, **kwargs).to(device)


def fit_transformer(x, y, spec, seed, folder, previous, progress):
    import torch
    params = spec['params']
    device = spec['device']
    check(device == 'cuda' and torch.cuda.is_available(), 'FT-Transformer requires CUDA')
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    generator = torch.Generator().manual_seed(seed)
    model = network(x.shape[1], params['n_blocks'], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params['lr'], weight_decay=params['weight_decay'])
    features = torch.as_tensor(x, dtype=torch.float32)
    targets = torch.as_tensor(y, dtype=torch.float32)
    start = 0
    if previous:
        state = torch.load(previous, map_location='cpu', weights_only=True)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['cpu'])
        torch.cuda.set_rng_state(state['cuda'])
        generator.set_state(state['shuffle'])
        start = state['epoch']
        del state
    model.train()
    for epoch in range(start + 1, params['epochs'] + 1):
        t0 = perf_counter()
        order = torch.randperm(len(y), generator=generator)
        loss_sum = torch.zeros((), device=device)
        for batch in order.split(params['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            logits = model(features[batch].to(device), None).flatten()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets[batch].to(device))
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * batch.numel()
        average = loss_sum.item() / len(y)
        check(np.isfinite(average), 'Nonfinite epoch loss')
        checkpoint = folder / f'epoch-{epoch:02}.pt'
        torch.save(dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        shuffle=generator.get_state(), cpu=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state()), checkpoint)
        progress(epoch=epoch, loss=average, seconds=perf_counter()-t0,
                 checkpoint=checkpoint.name, sha256=digest(checkpoint))
        # Only discard an older checkpoint from this same attempt after publishing the new one.
        if epoch > start + 1:
            (folder / f'epoch-{epoch-1:02}.pt').unlink()
    return model.eval()


class Predictor:
    def __init__(self, model, scaler, name, spec, width, device):
        self.model = model
        self.scaler = scaler
        self.name = name
        self.spec = spec
        self.width = width
        self.device = device

    def transform(self, x):
        if self.scaler is not None:
            x = self.scaler.transform(x)
        if self.name == FT:
            import torch
            return torch.as_tensor(x, dtype=torch.float32, device=self.device)
        return x

    def infer(self, prepared):
        if self.name == FT:
            import torch
            with torch.inference_mode():
                return self.model(prepared, None).flatten().sigmoid().cpu().numpy()
        return self.model.predict_proba(prepared)[:, 1]

    def predict(self, x):
        batch = self.spec['params'].get('batch_size', 32768)
        scores = np.concatenate([self.infer(self.transform(x[i:i+batch])) for i in range(0, len(x), batch)])
        check(scores.shape == (len(x),) and np.all((scores >= 0) & (scores <= 1)), 'Invalid probability')
        return scores.astype(np.float64, copy=False)

    def save(self, folder):
        model = self.model
        if self.name == FT:
            import torch
            torch.save(model.state_dict(), folder / 'weights.pt')
            model = None
        joblib.dump((self.name, self.spec, self.width, self.scaler, model), folder / 'model.joblib')

    @classmethod
    def load(cls, folder, cpu=False):
        # Only read the runner's own verified, trusted local checkpoints.
        name, spec, width, scaler, model = joblib.load(Path(folder) / 'model.joblib')
        device = 'cpu' if cpu else spec.get('device', 'cpu')
        if name == FT:
            import torch
            model = network(width, spec['params']['n_blocks'], device)
            model.load_state_dict(torch.load(folder / 'weights.pt', map_location=device, weights_only=True))
            model.eval()
        elif cpu and 'n_jobs' in model.get_params():
            model.set_params(n_jobs=1)
        return cls(model, scaler, name, spec, width, device)


def fit(x, y, name, spec, seed, threads, folder, previous, progress):
    random.seed(seed)
    np.random.seed(seed)
    scaler = StandardScaler().fit(x) if spec['scale'] == 'standard' else None
    features = scaler.transform(x) if scaler is not None else x
    if name == FT:
        model = fit_transformer(features, y, spec, seed, folder, previous, progress)
    else:
        model = estimator(name, spec['params'], seed, threads)
        model.fit(features, y)
        check(model.classes_.tolist() == [0, 1], 'Class order mismatch')
    return Predictor(model, scaler, name, spec, x.shape[1], spec.get('device', 'cpu'))
