"""Pages sized by a small language model's surprise instead of the fixed rule.

    python3 bench/surprise_pages.py DIR --seeds 1 2 3

Three conditions per seed, each one full 560x560 page of fresh random text:
  rule      the shipped adaptive preset (large type for tokens matching optical.HARD)
  surprise  the same share of tokens drawn large, chosen by surprise per character
  union     the rule's tokens plus the most surprising other words
Score with bench/study.py score DIR.
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import surprisal as S  # noqa: E402
from pixel import optical  # noqa: E402
from pixel.calibrate import SIDE, TEMPLATES  # noqa: E402

EXTRA = 0.5  # union: add this many extra words per rule token


def token_surprise(text: str) -> tuple[list[str], np.ndarray]:
    """Mean surprise per character for each token; spaces score 0."""
    toks = optical.adaptive_tokens(text)
    s = S.surprisal("".join(toks))
    out, pos = np.zeros(len(toks)), 0
    for i, t in enumerate(toks):
        if not t.isspace():
            out[i] = s[pos:pos + len(t)].mean()
        pos += len(t)
    return toks, out


def flags(text: str, cond: str) -> list[bool] | None:
    if cond == "rule":
        return None
    toks, score = token_surprise(text)
    rule = np.array([bool(optical.HARD.search(t)) for t in toks])
    words = np.array([not t.isspace() for t in toks])
    if cond == "surprise":
        k = int(rule.sum())
        pick = np.zeros(len(toks), bool)
        pick[np.argsort(-np.where(words, score, -1))[:k]] = True
        return pick.tolist()
    k = int(rule.sum() * EXTRA)
    pick = rule.copy()
    pick[np.argsort(-np.where(words & ~rule, score, -1))[:k]] = True
    return pick.tolist()


def render(text: str, cond: str):
    return optical.render_adaptive(text, page=SIDE, flags=flags(text, cond))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"); ap.add_argument("--seeds", type=int, nargs="+", required=True)
    a = ap.parse_args()
    S.load()
    root = Path(a.dir)
    for d in ("blind", "truth", "out"):
        (root / d).mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        for cond in ("rule", "surprise", "union"):
            r, lines = random.Random(7000 + seed), []
            while True:  # the longest run of sentences that fits one page
                lines.append(r.choice(TEMPLATES)(r))
                if len(render("\n".join(lines), cond)) > 1:
                    lines.pop()
                    break
            text = "\n".join(lines)
            f = flags(text, cond)
            toks = optical.adaptive_tokens(text)
            big = [t for i, t in enumerate(toks) if (f[i] if f else optical.HARD.search(t))]
            rule = [t for t in toks if optical.HARD.search(t)]
            kept = sum(1 for t in rule if t in big)
            render(text, cond)[0].image.save(root / "blind" / f"{cond}-s{seed}.png")
            (root / "truth" / f"{cond}-s{seed}.txt").write_text(text)
            extra = sorted({t for t in big if not optical.HARD.search(t)})
            print(f"{cond}-s{seed}: {len(text) / 400:.1f} chars/token, {len(big)} large tokens, "
                  f"{kept}/{len(rule)} of the rule's tokens large, other large words: {extra[:14]}")


if __name__ == "__main__":
    main()
