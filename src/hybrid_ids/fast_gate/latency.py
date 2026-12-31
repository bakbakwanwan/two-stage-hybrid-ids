"""Single-thread model and pipeline timing, plus validation-only selection."""
import time
from statistics import median

import numpy as np
from threadpoolctl import threadpool_limits

from .models import FT, Predictor



def benchmark(folder, trained, x, ids, cfg, cpu):
    model = Predictor.load(trained, cpu=cpu)
    if model.name == FT:
        import torch
        torch.set_num_threads(cfg['cpu_threads'])
    rng = np.random.default_rng(42)
    chosen = rng.choice(len(x), cfg['latency_samples'] + cfg['warmup'], replace=False)
    sample = x[chosen]
    n = cfg['warmup']
    threshold = cfg['threshold']
    clock = time.perf_counter_ns
    result = {}
    raw = dict(ids=ids[chosen[n:]])
    with threadpool_limits(limits=cfg['cpu_threads']):
        prepared = model.transform(sample)
        for scope in ('model', 'pipeline'):
            times = np.empty(len(sample))
            for i in range(len(sample)):
                batch = prepared[i:i+1] if scope == 'model' else sample[i:i+1]
                start = clock()
                if scope == 'model':
                    model.infer(batch)
                else:
                    model.infer(model.transform(batch)) >= threshold
                # GPU predictions have reached CPU in infer(), including the output copy.
                times[i] = clock() - start
            raw[scope + '_ns'] = times[n:]
            ms = times[n:] / 1e6
            result[scope] = dict(mean_ms=float(ms.mean()), **{
                f'p{q}_ms': float(np.percentile(ms, q)) for q in (50, 95, 99)})
        rates = {}
        for size in cfg['batches']:
            model.predict(sample[:min(size, len(sample))])
            start = clock()
            for i in range(n, len(sample), size):
                model.infer(model.transform(sample[i:i+size])) >= threshold
            rates[str(size)] = (len(sample)-n) * 1e9 / (clock()-start)
        result['flows_per_s'] = rates
    np.savez_compressed(folder / 'latency.npz', **raw)
    return result
