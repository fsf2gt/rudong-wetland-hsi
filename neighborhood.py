"""Core neighborhood routines adapted from the study's experimental code.

The 19 x 19 neighborhood is indexed with the verified target at (10, 10).
Window code 55 corresponds to the fixed center. Candidate codes are retained
in fixed-first order, as in the original sampling implementation.
"""
import numpy as np

FIXED = 55


def spatially_valid(code):
    row, col = divmod(int(code), 10)
    return all(
        0 <= a - size // 2 <= 10 < a - size // 2 + size <= 19
        for a in (row + 5, col + 5) for size in (10, 13)
    )


def screen(halo, threshold=0.1):
    """Screen a single 19 x 19 x 224 spectral neighborhood.

    Return the retained window codes, all 100 spectral angles in radians,
    and the 10 x 10 mean spectra of the retained windows.
    """
    halo = np.asarray(halo)
    if halo.shape != (19, 19, 224) or not np.isfinite(halo).all():
        raise ValueError("Expected a finite 19 x 19 x 224 array.")
    ref = halo[10, 10].astype("d")
    norm = np.linalg.norm(ref)
    if norm <= 0:
        raise ValueError("Zero reference spectrum.")
    codes, means = [], []
    angles = np.empty(100, dtype="d")
    for code in [FIXED] + [n for n in range(100) if n != FIXED]:
        r, c = divmod(code, 10)
        u = halo[r + 5, c + 5].astype("d")
        u_norm = np.linalg.norm(u)
        if u_norm <= 0:
            raise ValueError("Zero candidate spectrum.")
        angle = float(np.arccos(np.clip((ref @ u) / (norm * u_norm), -1., 1.)))
        angles[code] = angle
        if spatially_valid(code) and angle <= threshold:
            codes.append(code)
            means.append(halo[r:r + 10, c:c + 10].mean((0, 1), dtype="d"))
    return np.asarray(codes, dtype=np.int64), angles, np.asarray(means)


def weighted_samples(choices, train, augmented):
    """Give each training target unit total weight, split over its windows."""
    train = np.asarray(train)
    pool = np.asarray(choices)[train] if augmented else np.full((len(train), 1), FIXED)
    active = pool >= 0
    counts = active.sum(1)
    if not (counts > 0).all():
        raise ValueError("Empty candidate pool.")
    return np.repeat(train, counts), pool[active], np.repeat(1. / counts, counts)


def schedules(choices, train, seed, steps, augmented=True):
    """Draw one candidate per training target per update; preserve paired order."""
    pool = [v[v >= 0] for v in np.asarray(choices)[train]]
    rng = np.random.default_rng(seed)
    offsets, orders = [], []
    for _ in range(steps):
        offsets.append([v[rng.integers(len(v))] for v in pool])
        orders.append(rng.permutation(len(pool)))
    offsets = np.array(offsets, dtype=np.int16)
    if not augmented:
        offsets.fill(FIXED)
    return offsets, np.array(orders, dtype=np.int16)


def extract_patches(projected, owners, windows, model):
    """Extract model inputs from fold-specific projected neighborhoods."""
    if model not in ("DSFormer", "SSFTT", "HyperRoPE-SST"):
        raise ValueError("Unknown model.")
    patches = []
    for i, w in zip(owners, windows, strict=True):
        if not spatially_valid(w):
            raise ValueError("Invalid window code.")
        r, c = divmod(int(w), 10)
        if model == "DSFormer":
            patches.append(projected[i, r:r + 10, c:c + 10])
        else:
            patches.append(projected[i, r - 1:r + 12, c - 1:c + 12])
    x = np.ascontiguousarray(np.array(patches).transpose(0, 3, 1, 2))
    return x if model == "HyperRoPE-SST" else x[:, None]
