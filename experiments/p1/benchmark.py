"""Single-thread model and pipeline timing, plus validation-only selection."""
import time
from statistics import mean, median

import numpy as np
from threadpoolctl import threadpool_limits

from .models import FT, Predictor
from .prepare import check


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


def select(results, selection):
    stats = {}
    for name, runs in results.items():
        stats[name] = dict(recall=mean(r['attack_recall'] for r in runs),
                           fpr=mean(r['fpr'] for r in runs),
                           p95_ms=median(median(r['sessions']) for r in runs))

    def dominates(a, b):
        return (a['recall'] >= b['recall'] and a['fpr'] <= b['fpr']
                and a['p95_ms'] <= b['p95_ms'] and a != b)

    frontier = [name for name, row in stats.items() if not any(
        dominates(other, row) for other in stats.values())]
    limits = selection['limits']
    ref = selection['reference']
    check(all(v is None for v in limits.values()) or all(v is not None for v in limits.values()),
          'Supply all three limits or none')
    chosen = ref
    reason = 'reference_without_limits'
    if limits['max_fpr'] is not None:
        allowed = [name for name, row in stats.items()
                   if (stats[ref]['recall'] - row['recall']) * 100 <= limits['max_recall_loss_pp']
                   and row['fpr'] <= limits['max_fpr'] and row['p95_ms'] <= limits['max_p95_ms']]
        if allowed:
            chosen = min(allowed, key=lambda name: (stats[name]['p95_ms'], stats[name]['fpr'],
                                                    -stats[name]['recall']))
            reason = 'meets_limits'
        else:
            reason = 'no_eligible_model_reference_only'
    return dict(selected=chosen, reason=reason, frontier=frontier, validation=stats)
