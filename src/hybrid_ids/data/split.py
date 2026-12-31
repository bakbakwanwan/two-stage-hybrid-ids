import numpy as np
TRAIN, VALIDATION, TEST = 1, 2, 3
def stratify(y, eligible, seed):
    """Independently permute each class. Round each 20% reservation upward."""
    rng = np.random.Generator(np.random.PCG64(seed))
    role = np.zeros(len(y), dtype=np.uint8)
    for label in (0, 1):
        idx = np.flatnonzero(eligible & (y == label))
        rng.shuffle(idx)
        n_test = (len(idx) + 4) // 5
        n_val = (len(idx) - n_test + 4) // 5
        role[idx[:n_test]] = TEST
        role[idx[n_test:n_test+n_val]] = VALIDATION
        role[idx[n_test+n_val:]] = TRAIN
    return role
