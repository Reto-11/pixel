"""Repeated blind-reading study of the shipped renderer.

  python3 bench/study.py make DIR --seeds 1 2 3      one full 560x560 page per condition and seed
  python3 bench/study.py score DIR [DIR ...]         per-condition mean and range over the runs found

A reader is a fresh model session that sees one image and writes DIR/out/<name>.txt.
Pages hold prose with random names, numbers and codes, so nothing can be recalled or guessed.
"""
import argparse
import random
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
from blind import FACT, lev  # noqa: E402
from pixel import optical  # noqa: E402

from pixel.calibrate import CONDITIONS, fill  # noqa: E402


def make(args):
    root = Path(args.dir)
    for d in ("blind", "truth", "out"):
        (root / d).mkdir(parents=True, exist_ok=True)
    for cond in args.conditions:
        for seed in args.seeds:
            text = fill(seed * 100 + list(CONDITIONS).index(cond), CONDITIONS[cond])
            name = f"{cond}-s{seed}"
            CONDITIONS[cond](text)[0].image.save(root / "blind" / f"{name}.png")
            (root / "truth" / f"{name}.txt").write_text(text)
            print(f"{name}: {len(text)} chars, {len(text) / 400:.1f} chars/token")


def _norm(s: str) -> str:
    return " ".join(s.replace(optical.NEWLINE, " ").split())


def score(args):
    rows: dict[str, list[tuple[float, int, int, float]]] = {}
    for root in map(Path, args.dirs):
        for truth in sorted((root / "truth").glob("*.txt")):
            got = root / "out" / truth.name
            if not got.exists():
                continue
            t, g = _norm(truth.read_text()), _norm(got.read_text())
            tf, gf = FACT.findall(t), FACT.findall(g)
            import difflib
            ok = sum(b.size for b in difflib.SequenceMatcher(None, tf, gf, autojunk=False).get_matching_blocks())
            key = (f"{root.name}/" if len(args.dirs) > 1 else "") + truth.stem.rsplit("-s", 1)[0]
            rows.setdefault(key, []).append((1 - lev(t, g) / len(t), ok, len(tf), len(t) / 400))
    print(f"{'condition':28} {'runs':>4} {'chars/token':>11} {'chars correct (mean, min)':>26} {'numbers+codes':>14} {'per run':>30}")
    for key, r in rows.items():
        acc = [x[0] for x in r]
        ok, n = sum(x[1] for x in r), sum(x[2] for x in r)
        per = " ".join(f"{x[1]}/{x[2]}" for x in r)
        print(f"{key:28} {len(r):>4} {statistics.mean(x[3] for x in r):>11.1f} {statistics.mean(acc):>14.4f} {min(acc):>11.4f} {ok:>6}/{n:<4} {ok / n:.3f} {per:>30}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("dir"); m.add_argument("--seeds", type=int, nargs="+", required=True)
    m.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS)); m.set_defaults(fn=make)
    s = sub.add_parser("score"); s.add_argument("dirs", nargs="+"); s.set_defaults(fn=score)
    a = ap.parse_args(); a.fn(a)
