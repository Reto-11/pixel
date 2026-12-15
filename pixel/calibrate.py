"""Can this model read the pages? One known random page per preset, then a recommendation."""
import difflib
import random
import re
from pathlib import Path

from . import optical

SIDE = (560, 560)  # 400 image tokens
NAMES = "Mavrel Tosk Ilyane Brakk Odessa Quill Renwick Sato Umber Vexley Wren Yarrow Zane Calder Dunmore Esker Farrow Galt Hobb".split()
ADJ = "quarterly nightly partial final delayed routine urgent manual automated second".split()
SYS = "billing ingest search export login routing archive metrics cache payment".split()
TEAM = "platform storage identity growth reliability data".split()
DAY = "Monday Tuesday Wednesday Thursday Friday".split()
STRIP = ".,;:!?()[]{}\"'`*%"
MIN_HARD, MIN_WORDS = 0.90, 0.98  # a preset is usable when this share of hard tokens and of all words is read right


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
    "adaptive": lambda t: optical.render_adaptive(t, page=SIDE),
    "dense": lambda t: optical.render(t, "dense", flow=True, page=SIDE),
}


def fill(seed: int, render) -> str:
    """The longest run of random sentences that still fits on one page."""
    r = random.Random(seed)
    lines: list[str] = []
    while True:
        lines.append(r.choice(TEMPLATES)(r))
        if len(render("\n".join(lines))) > 1:
            return "\n".join(lines[:-1])


def hard_tokens(text: str) -> list[str]:
    """Words a reader cannot guess: anything with a digit, an identifier shape or a path."""
    out = []
    for w in text.replace(optical.NEWLINE, " ").split():
        w = w.strip(STRIP)
        if len(w) > 1 and optical.HARD.search(w):
            out.append(w)
    return out


def missing(answer: str, source: str) -> list[str]:
    """Hard tokens in the answer that appear nowhere in the source, in order, without repeats."""
    return list(dict.fromkeys(t for t in hard_tokens(answer) if t not in source))


def make(root: Path, seed: int = 1, conditions=CONDITIONS) -> list[str]:
    for d in ("blind", "truth", "out"):
        (root / d).mkdir(parents=True, exist_ok=True)
    names = []
    for cond in conditions:
        text = fill(seed * 100 + list(CONDITIONS).index(cond), CONDITIONS[cond])
        name = f"{cond}-s{seed}"
        CONDITIONS[cond](text)[0].image.save(root / "blind" / f"{name}.png")
        (root / "truth" / f"{name}.txt").write_text(text)
        names.append(name)
    return names


def _matched(a: list[str], b: list[str]) -> int:
    return sum(m.size for m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())


def score(root: Path) -> dict[str, dict]:
    """Per preset: share of words and of hard tokens read right, and how many misreads a source check would catch."""
    rows: dict[str, dict] = {}
    for truth in sorted((root / "truth").glob("*.txt")):
        got = root / "out" / truth.name
        if not got.exists():
            continue
        t, g = truth.read_text(), got.read_text()
        row = rows.setdefault(truth.stem.rsplit("-s", 1)[0], dict(runs=0, words=0, words_ok=0, hard=0, hard_ok=0, wrong=0, caught=0, chars=0))
        tw, gw, th, gh = t.split(), g.replace(optical.NEWLINE, " ").split(), hard_tokens(t), hard_tokens(g)
        row["runs"] += 1; row["chars"] += len(t)
        row["words"] += len(tw); row["words_ok"] += _matched(tw, gw)
        row["hard"] += len(th); row["hard_ok"] += _matched(th, gh)
        for op, _, _, x, y in difflib.SequenceMatcher(None, th, gh, autojunk=False).get_opcodes():
            if op in ("replace", "insert"):
                row["wrong"] += y - x
                row["caught"] += sum(w not in t for w in gh[x:y])
    return rows


def recommend(rows: dict[str, dict]) -> str:
    """The densest preset the reader handled, or plain text."""
    ok = [c for c, r in rows.items() if r["hard_ok"] / r["hard"] >= MIN_HARD and r["words_ok"] / r["words"] >= MIN_WORDS]
    return max(ok, key=lambda c: rows[c]["chars"] / rows[c]["runs"]) if ok else "text"
