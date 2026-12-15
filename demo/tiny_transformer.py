"""A complete transformer language model in plain numpy, small enough to read in one sitting.

    python3 tiny_transformer.py          train for about a minute on a CPU, then write some text
    python3 tiny_transformer.py check    compare the hand-written gradients against numeric ones

It reads text one character at a time and learns to predict the next character.
"""
import sys

import numpy as np

rng = np.random.default_rng(0)

# ---------------------------------------------------------------- 1. data
# Sentences from a tiny grammar: 5 subjects x 4 verbs x 5 places = 100 possible sentences.
# The model trains on 70 of them. If it later writes one of the other 30, it learned the
# pattern and did not just memorise.
SUBJECTS = ["the cat", "the dog", "a bird", "the fox", "a child"]
VERBS = ["sat on", "ran to", "looked at", "jumped over"]
PLACES = ["the mat", "the hill", "a river", "the door", "the moon"]
ALL = [f"{s} {v} {p}." for s in SUBJECTS for v in VERBS for p in PLACES]
rng.shuffle(ALL)
TRAIN, HELD_OUT = ALL[:70], set(ALL[70:])

chars = sorted(set("".join(ALL)) | {"\n"})
V = len(chars)                                  # vocabulary size: how many different characters exist
to_id = {c: i for i, c in enumerate(chars)}


def make_stream(n_sentences=4000):
    """A long run of training sentences in random order, as a list of character numbers."""
    text = "\n".join(rng.choice(TRAIN, n_sentences)) + "\n"
    return np.array([to_id[c] for c in text])


# ---------------------------------------------------------------- 2. the model's numbers
T = 32        # context length: how many characters the model can see at once
D = 48        # width: every character becomes a list of D numbers
HEADS = 4     # attention heads per layer, each D / HEADS wide
LAYERS = 2


def init():
    def w(*shape):
        return rng.normal(0, 0.08, shape)
    p = {"tok": w(V, D), "pos": w(T, D), "out": w(D, V), "lnf_g": np.ones(D), "lnf_b": np.zeros(D)}
    for i in range(LAYERS):
        p.update({f"{i}.ln1_g": np.ones(D), f"{i}.ln1_b": np.zeros(D), f"{i}.ln2_g": np.ones(D), f"{i}.ln2_b": np.zeros(D),
                  f"{i}.q": w(D, D), f"{i}.k": w(D, D), f"{i}.v": w(D, D), f"{i}.o": w(D, D),
                  f"{i}.w1": w(D, 4 * D), f"{i}.b1": np.zeros(4 * D), f"{i}.w2": w(4 * D, D), f"{i}.b2": np.zeros(D)})
    return p


# ---------------------------------------------------------------- 3. the building blocks
# Each block has a forward function (compute the output, remember what is needed later)
# and a backward function (given how the loss changes with the output, work out how it
# changes with the inputs and the weights). That second half is all "learning" is.

def layernorm(x, g, b):
    """Rescale each position's numbers to mean 0 and spread 1, so values never blow up."""
    mu = x.mean(-1, keepdims=True)
    sd = np.sqrt(x.var(-1, keepdims=True) + 1e-5)
    z = (x - mu) / sd
    return g * z + b, (z, sd, g)


def layernorm_back(dy, cache):
    z, sd, g = cache
    dz = dy * g
    dx = (dz - dz.mean(-1, keepdims=True) - z * (dz * z).mean(-1, keepdims=True)) / sd
    return dx, (dy * z).sum((0, 1)), dy.sum((0, 1))


def split(x):   # (batch, time, D) -> (batch, heads, time, D / heads)
    B, t, _ = x.shape
    return x.reshape(B, t, HEADS, D // HEADS).transpose(0, 2, 1, 3)


def merge(x):   # the reverse of split
    B, _, t, _ = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, t, D)


def attention(x, Wq, Wk, Wv, Wo):
    """Every position looks back at earlier positions and pulls in what it finds useful."""
    t = x.shape[1]
    q, k, v = split(x @ Wq), split(x @ Wk), split(x @ Wv)   # query: what am I looking for. key: what do I hold. value: what I hand over
    scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(D // HEADS)   # how well each query matches each key
    scores = scores + np.triu(np.full((t, t), -1e9), 1)          # the mask: no looking at later characters
    scores = scores - scores.max(-1, keepdims=True)
    w = np.exp(scores)
    w = w / w.sum(-1, keepdims=True)                             # softmax: each row of weights adds up to 1
    mixed = merge(w @ v)                                         # a weighted blend of the values
    return mixed @ Wo, (x, q, k, v, w, mixed, Wq, Wk, Wv, Wo)


def attention_back(dy, cache):
    x, q, k, v, w, mixed, Wq, Wk, Wv, Wo = cache
    dWo = np.einsum("btd,bte->de", mixed, dy)
    dmixed = split(dy @ Wo.T)
    dw = dmixed @ v.transpose(0, 1, 3, 2)
    dv = w.transpose(0, 1, 3, 2) @ dmixed
    dscores = w * (dw - (dw * w).sum(-1, keepdims=True)) / np.sqrt(D // HEADS)
    dq, dk, dv = merge(dscores @ k), merge(dscores.transpose(0, 1, 3, 2) @ q), merge(dv)
    grads = [np.einsum("btd,bte->de", x, d) for d in (dq, dk, dv)]
    return dq @ Wq.T + dk @ Wk.T + dv @ Wv.T, (*grads, dWo)


def mlp(x, w1, b1, w2, b2):
    """A small two-layer network applied to each position on its own: the thinking step."""
    h = np.maximum(0, x @ w1 + b1)
    return h @ w2 + b2, (x, h, w1, w2)


def mlp_back(dy, cache):
    x, h, w1, w2 = cache
    dh = (dy @ w2.T) * (h > 0)
    return dh @ w1.T, (np.einsum("btd,bte->de", x, dh), dh.sum((0, 1)), np.einsum("btd,bte->de", h, dy), dy.sum((0, 1)))


# ---------------------------------------------------------------- 4. the whole model
def forward(p, ids):
    """ids: (batch, time) character numbers. Returns a score for every possible next character."""
    t = ids.shape[1]
    x = p["tok"][ids] + p["pos"][:t]            # what the character is, plus where it sits
    caches = []
    for i in range(LAYERS):
        a, c1 = layernorm(x, p[f"{i}.ln1_g"], p[f"{i}.ln1_b"])
        a, c2 = attention(a, p[f"{i}.q"], p[f"{i}.k"], p[f"{i}.v"], p[f"{i}.o"])
        x = x + a                               # "residual": add the result on top, do not replace
        m, c3 = layernorm(x, p[f"{i}.ln2_g"], p[f"{i}.ln2_b"])
        m, c4 = mlp(m, p[f"{i}.w1"], p[f"{i}.b1"], p[f"{i}.w2"], p[f"{i}.b2"])
        x = x + m
        caches.append((c1, c2, c3, c4))
    x, cf = layernorm(x, p["lnf_g"], p["lnf_b"])
    return x @ p["out"], (ids, caches, cf, x)


def loss_and_grads(p, ids, targets):
    """Loss = how surprised the model was by the real next characters. Grads = which way to nudge every weight."""
    logits, (ids, caches, cf, xf) = forward(p, ids)
    B, t = ids.shape
    z = logits - logits.max(-1, keepdims=True)
    probs = np.exp(z) / np.exp(z).sum(-1, keepdims=True)
    loss = -np.log(probs[np.arange(B)[:, None], np.arange(t), targets]).mean()

    g = {}
    d = probs.copy()
    d[np.arange(B)[:, None], np.arange(t), targets] -= 1       # predicted minus actual
    d /= B * t
    g["out"] = np.einsum("btd,btv->dv", xf, d)
    dx, g["lnf_g"], g["lnf_b"] = layernorm_back(d @ p["out"].T, cf)
    for i in reversed(range(LAYERS)):                           # walk back through the layers
        c1, c2, c3, c4 = caches[i]
        dm, (g[f"{i}.w1"], g[f"{i}.b1"], g[f"{i}.w2"], g[f"{i}.b2"]) = mlp_back(dx, c4)
        dm, g[f"{i}.ln2_g"], g[f"{i}.ln2_b"] = layernorm_back(dm, c3)
        dx = dx + dm
        da, (g[f"{i}.q"], g[f"{i}.k"], g[f"{i}.v"], g[f"{i}.o"]) = attention_back(dx, c2)
        da, g[f"{i}.ln1_g"], g[f"{i}.ln1_b"] = layernorm_back(da, c1)
        dx = dx + da
    g["pos"] = np.zeros_like(p["pos"])
    g["pos"][:t] = dx.sum(0)
    g["tok"] = np.zeros_like(p["tok"])
    np.add.at(g["tok"], ids, dx)
    return loss, g


# ---------------------------------------------------------------- 5. training and writing
def train(p, steps=1500, batch=32, lr=3e-3):
    data = make_stream()
    m = {k: np.zeros_like(v) for k, v in p.items()}             # Adam: a running average of each gradient
    s = {k: np.zeros_like(v) for k, v in p.items()}             # and of its square, to pick a step size per weight
    for step in range(1, steps + 1):
        starts = rng.integers(0, len(data) - T - 1, batch)
        x = np.stack([data[i:i + T] for i in starts])
        y = np.stack([data[i + 1:i + T + 1] for i in starts])   # the same text shifted one character left
        loss, g = loss_and_grads(p, x, y)
        for k in p:
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            s[k] = 0.999 * s[k] + 0.001 * g[k] ** 2
            p[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(s[k] / (1 - 0.999 ** step)) + 1e-8)
        if step == 1 or step % 250 == 0:
            print(f"step {step:5d}  loss {loss:.3f}")


def write(p, n_sentences=20, temperature=0.7):
    """Start from a newline and keep sampling the next character from the model's own predictions."""
    ids, out = [to_id["\n"]], []
    while len(out) < n_sentences:
        logits, _ = forward(p, np.array([ids[-T:]]))
        z = logits[0, -1] / temperature                         # below 1 = play it safer, above 1 = take more risks
        probs = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
        ids.append(int(rng.choice(V, p=probs)))
        if chars[ids[-1]] == "\n":
            text = "".join(chars[i] for i in ids).split("\n")[-2]
            out.append(text)
    return out


def check():
    """Nudge single weights by a tiny amount and see whether the loss moves the way the gradients say."""
    p = init()
    x, y = rng.integers(0, V, (2, 8)), rng.integers(0, V, (2, 8))
    _, g = loss_and_grads(p, x, y)
    worst = 0.0
    for k in p:
        for _ in range(3):
            i = tuple(rng.integers(0, n) for n in p[k].shape)
            old = p[k][i]
            p[k][i] = old + 1e-5; up, _ = loss_and_grads(p, x, y)
            p[k][i] = old - 1e-5; down, _ = loss_and_grads(p, x, y)
            p[k][i] = old
            numeric = (up - down) / 2e-5
            worst = max(worst, abs(numeric - g[k][i]) / max(1e-8, abs(numeric) + abs(g[k][i])))
    print(f"largest relative difference between hand-written and numeric gradients: {worst:.2e}")


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        check()
        sys.exit()
    p = init()
    print(f"{sum(v.size for v in p.values()):,} weights, {V} characters, context of {T}")
    train(p)
    lines = write(p)
    print("\nthe model writes:")
    for line in lines:
        tag = "seen in training" if line in TRAIN else "NEW, never seen" if line in HELD_OUT else "not a valid sentence"
        print(f"  {line:32} {tag}")
