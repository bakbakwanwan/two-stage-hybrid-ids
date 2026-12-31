import numpy as np

def ties(ids, seed):
    """Use a keyed integer permutation so tie order is independent of future arrivals."""
    # SplitMix64 finalizer. Operations wrap modulo 2**64.
    z = ids.astype(np.uint64) + np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> 31)

def calibrate(scores):
    margins, counts = np.unique(abs(scores-.5),return_counts=True)
    end = np.searchsorted(counts.cumsum(),int(len(scores)*.005),side='right')
    return margins[end-1] if end else -1.0

def masks(split, ids, scores, margin):
    routes = {'confidence':abs(scores-.5)<=margin}
    if split=='chronological':
        selected = np.zeros(len(ids),bool)
        selected[np.argsort(ties(ids,42))[:len(ids)*5//1000]] = True
        routes['random'] = selected
    return routes
