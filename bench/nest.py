"""Small models inside a larger one: python3 bench/nest.py small tech|prose STEPS | scratch STEPS | pack STEPS

Two small models are trained on different kinds of text, placed side by side inside one model of
twice the width (pixel.nest), and that model is compared with each small one, with itself after more
training, and with a model of the same size trained from nothing. Results print as JSON lines.
"""
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from pixel.nest import nest  # noqa: E402
from pixel.tinylm import TinyLM, ids_of  # noqa: E402

SCRATCH = Path("/tmp/claude-0/s/222651267549/scratchpad")
OUT = SCRATCH / "nest"
OUT.mkdir(exist_ok=True)


def clean(parts):
    return "\n".join(" ".join(l.split()) for part in parts for l in part.split("\n") if l.strip())


def corpora():
    """(train, test) character ids for technical writing and for fiction; the last 5% of each is the test."""
    tech = [open(f, errors="replace").read() for f in sorted(glob.glob("/home/user/pstack/**/*.md", recursive=True))]
    tech += [(SCRATCH / "papers" / n / "paper.txt").read_text(errors="replace") for n in ("autoenc", "crutch", "glyph", "jenq", "vist", "vtcbench", "transport")]
    seen, prose = set(), []
    for line in open(SCRATCH / "quality" / "QuALITY.v1.0.1.htmlstripped.dev", encoding="utf-8"):
        row = json.loads(line)
        if row["article_id"] not in seen and sum(map(len, prose)) < 1_500_000:
            seen.add(row["article_id"]); prose.append(row["article"])
    out = {}
    for name, parts in (("tech", tech), ("prose", prose)):
        ids = ids_of(clean(parts))
        cut = int(len(ids) * 0.95)
        out[name] = (ids[:cut], ids[cut:])
    return out


def measure(lm, test, windows=300):
    """Loss in bits per character, and the share of characters the model predicts correctly with probability over one half."""
    starts = np.random.default_rng(7).integers(0, len(test) - lm.T - 1, windows)
    x = np.stack([test[i:i + lm.T] for i in starts]); y = np.stack([test[i + 1:i + lm.T + 1] for i in starts])
    z = lm.forward(x)[0].astype(np.float64)
    p = np.exp(z - z.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    right = np.take_along_axis(p, y[..., None], -1)[..., 0]
    return round(float(-np.log2(right).mean()), 3), round(float(((p.argmax(-1) == y) & (p.max(-1) > 0.5)).mean()), 3)


def report(name, lm, data, **extra):
    row = {"model": name, "weights": sum(v.size for v in lm.p.values()), **extra}
    for kind in ("tech", "prose"):
        row[kind + "_bits"], row[kind + "_skippable"] = measure(lm, data[kind][1])
    print(json.dumps(row), flush=True)


def main():
    data, mode = corpora(), sys.argv[1]
    mixed = np.concatenate([data["tech"][0], data["prose"][0]])
    quiet = lambda s: None
    t0 = time.time()
    if mode == "small":
        kind, steps = sys.argv[2], int(sys.argv[3])
        lm = TinyLM(48, 4, 2, 64, seed=1 if kind == "tech" else 2)
        lm.train(data[kind][0], steps, log=quiet)
        lm.save(OUT / f"small-{kind}.npz")
        report(f"small, trained on {kind}", lm, data, steps=steps, seconds=round(time.time() - t0))
    elif mode == "scratch":
        lm = TinyLM(96, 8, 2, 64, seed=3)
        lm.train(mixed, int(sys.argv[2]), log=quiet)
        report("large, trained from nothing on both", lm, data, steps=int(sys.argv[2]), seconds=round(time.time() - t0))
    elif mode == "pack":
        small = [TinyLM.load(OUT / f"small-{k}.npz") for k in ("tech", "prose")]
        big = nest(small)
        x = mixed[:640].reshape(10, 64)
        gap = float(np.abs(big.forward(x)[0] - 0.5 * (small[0].forward(x)[0] + small[1].forward(x)[0])).max())
        report("large, holding both small models", big, data, steps=0, largest_gap_from_average_of_small=gap)
        report("large, holding both, scores added not averaged", nest(small, [1, 1]), data, steps=0)
        steps = int(sys.argv[2])
        for done in (steps // 4, steps):
            lm = nest(small)
            t0 = time.time()
            lm.train(mixed, done, lr=1e-3, seed=5, log=quiet)
            report("large, holding both, then trained on both", lm, data, steps=done, seconds=round(time.time() - t0))
        off = np.ones((96, 96), bool); off[:48, :48] = off[48:, 48:] = False
        print(json.dumps({"cross_weights_mean_size": float(np.abs(lm.p["0.q"][off]).mean()), "own_weights_mean_size": float(np.abs(lm.p["0.q"][~off]).mean())}))


main()
