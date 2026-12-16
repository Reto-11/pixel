"""A small character-level transformer in plain numpy: the model, its gradients, training, and saving.

It predicts the next character from up to `context` earlier ones. pixel.skip uses those predictions
to leave out the characters a reader does not need to be shown.
"""
import string
from pathlib import Path

import numpy as np

CHARS = sorted(set(string.printable) - set("\t\r\x0b\x0c"))  # printable ASCII and newline
UNKNOWN = CHARS.index("?")
TO_ID = {c: i for i, c in enumerate(CHARS)}
DEFAULT = Path(__file__).parent / "weights" / "tinylm.npz"


def ids_of(text: str) -> np.ndarray:
    return np.array([TO_ID.get(c, UNKNOWN) for c in text], dtype=np.int64)


class TinyLM:
    def __init__(self, width=64, heads=4, layers=2, context=64, seed=0, dtype=np.float32, groups=1):
        """`groups` splits the width into equal parts that are normalised separately (see pixel.nest)."""
        self.D, self.H, self.L, self.T, self.V, self.dtype, self.G = width, heads, layers, context, len(CHARS), dtype, groups
        rng = np.random.default_rng(seed)
        D, V = self.D, self.V

        def w(*shape):
            return rng.normal(0, 0.08, shape).astype(dtype)

        p = {"tok": w(V, D), "pos": w(context, D), "out": w(D, V), "lnf_g": np.ones(D, dtype), "lnf_b": np.zeros(D, dtype)}
        for i in range(layers):
            p.update({f"{i}.ln1_g": np.ones(D, dtype), f"{i}.ln1_b": np.zeros(D, dtype),
                      f"{i}.ln2_g": np.ones(D, dtype), f"{i}.ln2_b": np.zeros(D, dtype),
                      f"{i}.q": w(D, D), f"{i}.k": w(D, D), f"{i}.v": w(D, D), f"{i}.o": w(D, D),
                      f"{i}.w1": w(D, 4 * D), f"{i}.b1": np.zeros(4 * D, dtype), f"{i}.w2": w(4 * D, D), f"{i}.b2": np.zeros(D, dtype)})
        self.p = p
        self.mask = np.triu(np.full((context, context), -1e9, dtype), 1)  # no looking at later characters
        self.scale = dtype(1 / np.sqrt(D // heads))

    # ---- pieces: each has a forward pass and a backward pass
    def _ln(self, x, g, b):
        parts = x.reshape(*x.shape[:-1], self.G, -1)
        mu = parts.mean(-1, keepdims=True)
        sd = np.sqrt(parts.var(-1, keepdims=True) + x.dtype.type(1e-5))
        z = (parts - mu) / sd
        return g * z.reshape(x.shape) + b, (z, sd, g)

    def _ln_back(self, dy, cache):
        z, sd, g = cache
        dz = (dy * g).reshape(z.shape)
        dx = (dz - dz.mean(-1, keepdims=True) - z * (dz * z).mean(-1, keepdims=True)) / sd
        return dx.reshape(dy.shape), (dy * z.reshape(dy.shape)).sum((0, 1)), dy.sum((0, 1))

    def _split(self, x):
        B, t, _ = x.shape
        return x.reshape(B, t, self.H, self.D // self.H).transpose(0, 2, 1, 3)

    def _merge(self, x):
        B, _, t, _ = x.shape
        return x.transpose(0, 2, 1, 3).reshape(B, t, self.D)

    def _attn(self, x, Wq, Wk, Wv, Wo):
        t = x.shape[1]
        q, k, v = self._split(x @ Wq), self._split(x @ Wk), self._split(x @ Wv)
        s = q @ k.transpose(0, 1, 3, 2) * self.scale + self.mask[:t, :t]
        w = np.exp(s - s.max(-1, keepdims=True))
        w = w / w.sum(-1, keepdims=True)
        mixed = self._merge(w @ v)
        return mixed @ Wo, (x, q, k, v, w, mixed, Wq, Wk, Wv, Wo)

    def _attn_back(self, dy, cache):
        x, q, k, v, w, mixed, Wq, Wk, Wv, Wo = cache
        dWo = np.einsum("btd,bte->de", mixed, dy)
        dmixed = self._split(dy @ Wo.T)
        dw = dmixed @ v.transpose(0, 1, 3, 2)
        dv = w.transpose(0, 1, 3, 2) @ dmixed
        ds = w * (dw - (dw * w).sum(-1, keepdims=True)) * self.scale
        dq, dk, dv = self._merge(ds @ k), self._merge(ds.transpose(0, 1, 3, 2) @ q), self._merge(dv)
        grads = [np.einsum("btd,bte->de", x, d) for d in (dq, dk, dv)]
        return dq @ Wq.T + dk @ Wk.T + dv @ Wv.T, (*grads, dWo)

    @staticmethod
    def _mlp(x, w1, b1, w2, b2):
        h = np.maximum(0, x @ w1 + b1)
        return h @ w2 + b2, (x, h, w1, w2)

    @staticmethod
    def _mlp_back(dy, cache):
        x, h, w1, w2 = cache
        dh = (dy @ w2.T) * (h > 0)
        return dh @ w1.T, (np.einsum("btd,bte->de", x, dh), dh.sum((0, 1)), np.einsum("btd,bte->de", h, dy), dy.sum((0, 1)))

    # ---- the whole model
    def forward(self, ids):
        p, t = self.p, ids.shape[1]
        x = p["tok"][ids] + p["pos"][:t]
        caches = []
        for i in range(self.L):
            a, c1 = self._ln(x, p[f"{i}.ln1_g"], p[f"{i}.ln1_b"])
            a, c2 = self._attn(a, p[f"{i}.q"], p[f"{i}.k"], p[f"{i}.v"], p[f"{i}.o"])
            x = x + a
            m, c3 = self._ln(x, p[f"{i}.ln2_g"], p[f"{i}.ln2_b"])
            m, c4 = self._mlp(m, p[f"{i}.w1"], p[f"{i}.b1"], p[f"{i}.w2"], p[f"{i}.b2"])
            x = x + m
            caches.append((c1, c2, c3, c4))
        x, cf = self._ln(x, p["lnf_g"], p["lnf_b"])
        return x @ p["out"], (ids, caches, cf, x)

    def loss_and_grads(self, ids, targets):
        p = self.p
        logits, (ids, caches, cf, xf) = self.forward(ids)
        B, t = ids.shape
        z = logits - logits.max(-1, keepdims=True)
        probs = np.exp(z) / np.exp(z).sum(-1, keepdims=True)
        rows, cols = np.arange(B)[:, None], np.arange(t)
        loss = float(-np.log(probs[rows, cols, targets]).mean())
        g = {}
        d = probs
        d[rows, cols, targets] -= 1
        d = d / self.dtype(B * t)
        g["out"] = np.einsum("btd,btv->dv", xf, d)
        dx, g["lnf_g"], g["lnf_b"] = self._ln_back(d @ p["out"].T, cf)
        for i in reversed(range(self.L)):
            c1, c2, c3, c4 = caches[i]
            dm, (g[f"{i}.w1"], g[f"{i}.b1"], g[f"{i}.w2"], g[f"{i}.b2"]) = self._mlp_back(dx, c4)
            dm, g[f"{i}.ln2_g"], g[f"{i}.ln2_b"] = self._ln_back(dm, c3)
            dx = dx + dm
            da, (g[f"{i}.q"], g[f"{i}.k"], g[f"{i}.v"], g[f"{i}.o"]) = self._attn_back(dx, c2)
            da, g[f"{i}.ln1_g"], g[f"{i}.ln1_b"] = self._ln_back(da, c1)
            dx = dx + da
        g["pos"] = np.zeros_like(p["pos"])
        g["pos"][:t] = dx.sum(0)
        g["tok"] = np.zeros_like(p["tok"])
        np.add.at(g["tok"], ids, dx)
        return loss, g

    def train(self, data: np.ndarray, steps=3000, batch=64, lr=3e-3, seed=0, log=print):
        """Adam with a learning rate that falls to a tenth by the end."""
        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        s = {k: np.zeros_like(v) for k, v in self.p.items()}
        recent = []
        for step in range(1, steps + 1):
            starts = rng.integers(0, len(data) - self.T - 1, batch)
            x = np.stack([data[i:i + self.T] for i in starts])
            y = np.stack([data[i + 1:i + self.T + 1] for i in starts])
            loss, g = self.loss_and_grads(x, y)
            recent.append(loss)
            rate = lr * 0.1 ** (step / steps)
            for k in self.p:
                m[k] = 0.9 * m[k] + 0.1 * g[k]
                s[k] = 0.999 * s[k] + 0.001 * g[k] ** 2
                self.p[k] -= (rate * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(s[k] / (1 - 0.999 ** step)) + 1e-8)).astype(self.dtype)
            if step % 500 == 0 or step == 1:
                log(f"step {step:5d}  loss {np.mean(recent[-200:]):.3f}")

    def next_char(self, context: str) -> tuple[str, float]:
        """The most likely next character after `context`, and the model's probability for it."""
        ids = ids_of(("\n" + context)[-self.T:])[None]
        logits, _ = self.forward(ids)
        z = logits[0, -1].astype(np.float64)
        z = np.exp(z - z.max())
        i = int(z.argmax())
        return CHARS[i], float(z[i] / z.sum())

    def save(self, path=DEFAULT):
        np.savez_compressed(path, _shape=np.array([self.D, self.H, self.L, self.T, self.G]), **self.p)

    @classmethod
    def load(cls, path=DEFAULT):
        z = np.load(path)
        D, H, L, T, *G = (int(v) for v in z["_shape"])
        lm = cls(D, H, L, T, groups=G[0] if G else 1)
        lm.p = {k: z[k] for k in z.files if k != "_shape"}
        return lm
