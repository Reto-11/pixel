"""Check marks on dense pages: does one extra character per number expose a misread?

  python3 bench/checkmark.py make DIR --seeds 1 2 3 4    one 560x560 page per seed (--preset dense or adaptive), every number and code marked
  python3 bench/checkmark.py score DIR                   what a program finds in the readers' transcriptions
  python3 bench/checkmark.py replay STUDY_DIR            what the mark would have caught in earlier unmarked runs

Each word holding a digit is followed by ^ and one character computed from the word (position-weighted
sum of its letters and digits, modulo the number of mark symbols). A wrong character or swapped neighbours almost always changes the
mark. The reader only copies what it sees; a program redoes the sum.
"""
import argparse
import difflib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from pixel import optical  # noqa: E402
from pixel.calibrate import CONDITIONS, SIDE, STRIP, fill  # noqa: E402

SYMBOLS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ+"
LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"  # 23 marks, none of which looks like a digit
MARKS = SYMBOLS  # the first runs used all 37; `make --letters` switches to LETTERS
MARKED = re.compile(r"(\S*\d\S*?)\^(\S)")


def mark(word: str) -> str:
    vals = [SYMBOLS.index(c) for c in word.upper() if c.isascii() and c.isalnum()]
    return MARKS[sum((i + 1) * v for i, v in enumerate(vals)) % len(MARKS)]


def use_marks(root: Path, letters=None):
    global MARKS
    if letters:
        (root / "marks.txt").write_text(LETTERS)
    MARKS = (root / "marks.txt").read_text() if (root / "marks.txt").exists() else SYMBOLS


def core(word: str) -> str:
    return word.strip(STRIP)


def add_marks(text: str) -> str:
    def one(m):
        w = m.group(0)
        c = core(w)
        if not any(ch.isdigit() for ch in c):
            return w
        at = w.index(c) + len(c)
        return w[:at] + "^" + mark(c) + w[at:]
    return re.sub(r"\S+", one, text)


def numbers(text: str) -> list[str]:
    return [core(w) for w in text.split() if any(ch.isdigit() for ch in core(w))]


PRESET = "dense"


def render(text):
    return CONDITIONS[PRESET](add_marks(text))


def make(args):
    root = Path(args.dir)
    for d in ("blind", "truth", "out"):
        (root / d).mkdir(parents=True, exist_ok=True)
    global PRESET
    PRESET = args.preset
    use_marks(root, args.letters)
    for seed in args.seeds:
        text, plain = fill(seed * 100 + 2, render), fill(seed * 100 + 2, CONDITIONS[PRESET])
        render(text)[0].image.save(root / "blind" / f"marked-s{seed}.png")
        (root / "truth" / f"marked-s{seed}.txt").write_text(text)
        print(f"marked-s{seed}: {len(text)} chars of source on the page ({len(plain)} without marks), {len(numbers(text))} marked words")


def score(args):
    use_marks(Path(args.dir))
    root, total = Path(args.dir), dict(words=0, right=0, false_alarm=0, wrong=0, caught=0, mark_lost=0, in_source=0)
    for truth in sorted((root / "truth").glob("*.txt")):
        got = root / "out" / truth.name
        if not got.exists():
            continue
        t = truth.read_text()
        want = numbers(t)
        read = [(core(m.group(1)), m.group(2)) for m in MARKED.finditer(got.read_text().replace(optical.NEWLINE, " "))]
        row = dict.fromkeys(total, 0)
        row["words"] = len(want)
        for op, a, b, x, y in difflib.SequenceMatcher(None, want, [r[0] for r in read], autojunk=False).get_opcodes():
            if op == "equal":
                row["right"] += b - a
                row["false_alarm"] += sum(mark(w) != m for w, m in read[x:y])
            elif op == "delete":
                row["wrong"] += b - a; row["mark_lost"] += b - a
            else:
                n = max(b - a, y - x) if op == "replace" else 0
                row["wrong"] += n
                row["caught"] += sum(mark(w) != m for w, m in read[x:y]) + max(0, (b - a) - (y - x))
                row["in_source"] += sum(w in t for w, _ in read[x:y])
                for (w, m), tw in zip(read[x:y], want[a:b]):
                    if mark(w) == m:
                        print(f"  missed: page has {tw}, reader wrote {w}^{m}")
        print(truth.stem, row)
        for k in total:
            total[k] += row[k]
    print("all", total)


def replay(args):
    from pixel.calibrate import hard_tokens
    root = Path(args.dir)
    for cond in ("dense", "adaptive", "exact"):
        n = source = digit_sum = weighted = 0
        for truth in sorted((root / "truth").glob(cond + "-*.txt")):
            got = root / "out" / truth.name
            if not got.exists():
                continue
            t = truth.read_text()
            th, gh = hard_tokens(t), hard_tokens(got.read_text())
            for op, a, b, x, y in difflib.SequenceMatcher(None, th, gh, autojunk=False).get_opcodes():
                if op == "replace" and b - a == y - x:
                    for u, v in zip(th[a:b], gh[x:y]):
                        ds = lambda w: sum(int(c) for c in w if c.isdigit()) % 10
                        n += 1; source += v not in t; digit_sum += ds(u) != ds(v); weighted += mark(u) != mark(v)
        print(f"{cond}: {n} misread words; absent from source {source}; plain digit sum differs {digit_sum}; weighted mark differs {weighted}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("dir"); m.add_argument("--seeds", type=int, nargs="+", required=True)
    m.add_argument("--preset", default="dense", choices=["dense", "adaptive"])
    m.add_argument("--letters", action="store_true"); m.set_defaults(fn=make)
    for name, fn in (("score", score), ("replay", replay)):
        s = sub.add_parser(name); s.add_argument("dir"); s.set_defaults(fn=fn)
    a = ap.parse_args(); a.fn(a)
