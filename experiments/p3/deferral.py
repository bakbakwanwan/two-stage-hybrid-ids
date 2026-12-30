"""Label-free D2 routing and separate evaluation on aligned arrays."""
from time import perf_counter_ns

import numpy as np

from experiments.p1.metrics import ratio, selective
from experiments.p1.prepare import check

# Integer per-mille units prevent fractional budget drift.
BUDGETS = (1, 5, 10, 20, 50, 100)
LLM_BUDGETS = (5, 10, 20)
WINDOWS = (1, 5, 10)


def probabilities(values, n):
    arr = np.asarray(values, dtype=np.float64)
    check(arr.shape == (n,) and np.all((arr >= 0) & (arr <= 1)), 'Invalid probability vector')
    return arr


def ties(ids, seed):
    """Use a keyed integer permutation so tie order is independent of future arrivals."""
    # SplitMix64 finalizer. Operations wrap modulo 2**64.
    z = ids.astype(np.uint64) + np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> 31)


def route(ids, gate, policy, budget, *, seed=42, margin=None, auxiliary=None,
          end_us=None, seconds=None, cap=None):
    """Return selection mask and cost metadata. U4 can be global or windowed."""
    ids = np.asarray(ids)
    n = ids.size
    check(ids.ndim == 1 and n and ids.dtype.kind in 'iu' and np.all(ids >= 0)
          and len(np.unique(ids)) == n, 'Expected unique unsigned row IDs')
    check(policy in ('U0', 'U1', 'U2', 'U3', 'U4') and type(budget) is int
          and budget in BUDGETS, 'Unknown policy or budget (per mille)')
    window = seconds is not None
    check((policy == 'U4' or window == (policy == 'U3')) and window == (end_us is not None),
          'Window needs both width and timestamps and is restricted to U3/U4')
    check(cap is None or (window and type(cap) is int and cap >= 0), 'Invalid per-window cap')
    gate = probabilities(gate, n)
    start = perf_counter_ns()
    k = n * budget // 1000
    selected = np.zeros(n, dtype=bool)
    stats = dict(policy=policy, budget=budget / 1000, seconds=seconds, cap=cap,
                 planned=k, cap_dropped=0, peak_requests=None, window_wait_p95_ms=None)
    if policy == 'U1':
        check(margin is not None and 0 <= margin <= .5, 'Missing frozen U1 margin')
        selected = np.abs(gate - .5) <= margin
    else:
        tie = ties(ids, seed)
        priority = np.abs(gate - .5)
        if policy == 'U4':
            priority = -np.abs(gate - probabilities(auxiliary, n))
        if not window:
            order = np.argsort(tie) if policy == 'U0' else np.lexsort((tie, priority))
            selected[order[:k]] = True
        else:
            end = np.asarray(end_us)
            check(type(seconds) is int and seconds in WINDOWS and end.shape == (n,)
                  and end.dtype.kind in 'iu' and np.all(end >= 0), 'Invalid flow-end clock')
            width = seconds * 1_000_000
            bucket = end // width
            order = np.lexsort((tie, priority, bucket))
            _, counts = np.unique(bucket[order], return_counts=True)
            ends = counts.cumsum()
            begins = ends - counts
            quota = ends * budget // 1000 - begins * budget // 1000
            if cap is not None:
                quota = np.minimum(quota, cap)
            ranks = np.arange(n) - np.repeat(begins, counts)
            selected[order] = ranks < np.repeat(quota, counts)
            stats.update(cap_dropped=k - int(quota.sum()), peak_requests=int(quota.max()))
            if selected.any():
                waits = width - end[selected] % width
                stats['window_wait_p95_ms'] = float(np.percentile(waits, 95) / 1000)
    stats['routing_ms'] = (perf_counter_ns() - start) / 1e6
    count = int(selected.sum())
    stats.update(deferred=count, excess=max(count-k, 0), shortfall=max(k-count, 0),
                 budget_violation=count > k)
    return selected, stats


def evaluate(y, gate, seen_status, mask):
    y, status, mask = map(np.asarray, (y, seen_status, mask))
    check(y.ndim == 1 and y.shape == mask.shape == status.shape and mask.dtype.kind == 'b'
          and np.isin(y, [0, 1]).all() and np.all(np.where(y == 0, status == -1,
                                                          np.isin(status, [0, 1]))),
          'Expected aligned binary labels and P1 attack_seen_status')
    pred = probabilities(gate, len(y)) >= .5
    metrics = selective(y, pred, mask)
    misses = (status == 0) & ~pred
    metrics.update(unseen_fn=int(misses.sum()), caught_unseen_fn=int((misses & mask).sum()),
                   unseen_fn_capture=ratio(int((misses & mask).sum()), int(misses.sum())))
    return metrics
