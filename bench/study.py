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

SIDE = (560, 560)  # 400 image tokens
NAMES = "Mavrel Tosk Ilyane Brakk Odessa Quill Renwick Sato Umber Vexley Wren Yarrow Zane Calder Dunmore Esker Farrow Galt Hobb".split()
ADJ = "quarterly nightly partial final delayed routine urgent manual automated second".split()
SYS = "billing ingest search export login routing archive metrics cache payment".split()
TEAM = "platform storage identity growth reliability data".split()
DAY = "Monday Tuesday Wednesday Thursday Friday".split()


def _code(r):
    return "".join(r.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(2)) + "-" + str(r.randint(100, 9999))


TEMPLATES = [
    lambda r: f"During the {r.choice(ADJ)} review of the {r.choice(SYS)} pipeline, {r.choice(NAMES)} noted that the queue depth had drifted to {r.randint(120, 98000)} and asked the {r.choice(TEAM)} team to open ticket #{r.randint(10000, 99999)} before the {r.choice(DAY)} release.",
    lambda r: f"The {r.choice(SYS)} service was moved to host {_code(r)} after {r.randint(2, 59)} failed health checks, and {r.choice(NAMES)} confirmed that latency settled near {r.randint(11, 950)} ms once the {r.choice(ADJ)} backup had finished.",
    lambda r: f"{r.choice(NAMES)} and {r.choice(NAMES)} agreed that the {r.choice(ADJ)} rollout should wait until the {r.choice(TEAM)} team sets retry_{r.choice(SYS)}_ms to {r.randint(50, 90000)} and the error mask reads 0x{r.randint(0, 65535):04X} on every node.",
    lambda r: f"Nobody on the {r.choice(TEAM)} team could explain why the {r.choice(SYS)} job kept writing to bucket {_code(r)}, so the {r.choice(ADJ)} cleanup was postponed and the budget was cut from {r.randint(1000, 99000)} to {r.randint(100, 999)} credits.",
]
CONDITIONS = {
    "exact": lambda t: optical.render(t, "exact", flow=True, page=SIDE),
    "dense": lambda t: optical.render(t, "dense", flow=True, page=SIDE),
    "adaptive": lambda t: optical.render_adaptive(t, page=SIDE),
}


def fill(seed: int, render) -> str:
    """The longest run of sentences that still fits on one page."""
    r = random.Random(seed)
    lines: list[str] = []
    while True:
        lines.append(r.choice(TEMPLATES)(r))
        if len(render("\n".join(lines))) > 1:
            return "\n".join(lines[:-1])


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
