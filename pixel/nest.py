"""Put several small trained models inside the weights of one larger model.

Each small model gets its own slice of the larger model's width. Every weight matrix of the larger
model is the small models' matrices laid corner to corner, with zeros everywhere else, so no signal
crosses from one slice to another. The larger model normalises each slice separately (`groups`),
which is what keeps the slices independent. Its output is then exactly the weighted sum of the small
models' outputs, and training it further is free to fill in the zeros.
"""
import numpy as np

from .tinylm import TinyLM


def _corner_to_corner(blocks):
    out = np.zeros((sum(b.shape[0] for b in blocks), sum(b.shape[1] for b in blocks)), blocks[0].dtype)
    r = c = 0
    for b in blocks:
        out[r:r + b.shape[0], c:c + b.shape[1]] = b
        r, c = r + b.shape[0], c + b.shape[1]
    return out


def nest(models: list[TinyLM], weights: list[float] | None = None) -> TinyLM:
    """One model whose scores for the next character are sum(weights[i] * scores of models[i])."""
    first = models[0]
    if any((m.D, m.H, m.L, m.T, m.G) != (first.D, first.H, first.L, first.T, 1) for m in models):
        raise ValueError("the small models must share one shape and use a single normalisation group")
    weights = weights or [1 / len(models)] * len(models)
    n = len(models)
    big = TinyLM(first.D * n, first.H * n, first.L, first.T, dtype=first.dtype, groups=n)
    for key in first.p:
        parts = [m.p[key] for m in models]
        if key == "out":
            big.p[key] = np.concatenate([p * first.dtype(w) for p, w in zip(parts, weights)], 0)
        elif key in ("tok", "pos") or parts[0].ndim == 1:
            big.p[key] = np.concatenate(parts, -1)
        else:
            big.p[key] = _corner_to_corner(parts)
    return big
