"""Blind reading test: how small can text get before a model misreads it?

  python3 bench/blind.py make DIR    writes DIR/blind/<size>.png and DIR/truth/<size>.txt
  python3 bench/blind.py score DIR   compares DIR/out/<size>.txt with the truth

Between the two, give each image to a fresh model session that sees nothing else and have
it write its transcription to DIR/out/<size>.txt. The text is random names, numbers and
codes, so a reader cannot fill gaps from context.
"""
import difflib
import random
import re
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent.parent))
from pixel.optical import FONT  # noqa: E402

SIZES = {"px7": (7, 8), "px8": (8, 9), "px9": (9, 10), "px10": (10, 11), "px11": (11, 13)}  # font px, line px
SIDE = 560  # 20 x 20 patches = 400 image tokens
NAMES = "Mavrel Tosk Ilyane Brakk Odessa Quill Renwick Sato Umber Vexley Wren Yarrow Zane Calder Dunmore Esker Farrow Galt Hobb".split()
NOUNS = "crates valves ledgers sensors pallets drums coils filters gaskets relays beacons spindles".split()
VERBS = "delivered inspected rejected recalibrated shipped logged sealed replaced audited misplaced".split()
PLACES = "depot annex hangar quay silo vault kiln foundry".split()
FACT = re.compile(r"[A-Z]{2}-\d+|#\d+|0x[0-9A-F]{4}|\b\d+\b")


def doc(seed: int, nchars: int) -> str:
    r = random.Random(seed)
    out: list[str] = []
    while sum(len(l) + 1 for l in out) < nchars:
        k = r.random()
        code = "".join(r.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(2)) + "-" + str(r.randint(100, 9999))
        if k < 0.6:
            out.append(f"{r.choice(NAMES)} {r.choice(VERBS)} {r.randint(11, 9876)} {r.choice(NOUNS)} at {r.choice(PLACES)} {code} "
                       f"after {r.randint(2, 59)} minutes, citing ticket #{r.randint(10000, 99999)}.")
        elif k < 0.8:
            out.append(f"  retry_{r.choice(NOUNS)}_ms = {r.randint(50, 90000)}  # owner: {r.choice(NAMES).lower()}@{code.lower()}.example")
        else:
            out.append(f"if (queue[{r.randint(0, 63)}].state == 0x{r.randint(0, 65535):04X}) {{ flush({r.choice(NOUNS)}, {r.randint(1, 512)}); }}")
    return "\n".join(out)


def make(root: Path) -> None:
    for d in ("blind", "truth", "out"):
        (root / d).mkdir(parents=True, exist_ok=True)
    for i, (name, (px, line)) in enumerate(SIZES.items()):
        font = ImageFont.truetype(str(FONT), px)
        cols, rows = int(SIDE // font.getlength("M")), SIDE // line
        lines: list[str] = []
        for l in doc(4000 + i, cols * rows).split("\n"):
            lines += textwrap.wrap(l, cols, drop_whitespace=False, replace_whitespace=False) or [""]
        lines = lines[:rows]
        im = Image.new("L", (SIDE, SIDE), 255)
        d = ImageDraw.Draw(im)
        for r, l in enumerate(lines):
            d.text((0, r * line), l, font=font, fill=0)
        im.save(root / "blind" / f"{name}.png")
        (root / "truth" / f"{name}.txt").write_text("\n".join(lines))
        chars = sum(map(len, lines))
        print(f"{name}: {chars} chars on 400 image tokens = {chars / 400:.1f} chars/token")


def lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score(root: Path) -> None:
    for truth in sorted((root / "truth").glob("*.txt")):
        got = root / "out" / truth.name
        if not got.exists():
            print(f"{truth.stem}: no transcription")
            continue
        t, g = " ".join(truth.read_text().split()), " ".join(got.read_text().split())
        tf, gf = FACT.findall(t), FACT.findall(g)
        ok = sum(b.size for b in difflib.SequenceMatcher(None, tf, gf, autojunk=False).get_matching_blocks())
        print(f"{truth.stem}: chars {1 - lev(t, g) / len(t):.4f}  numbers and codes {ok}/{len(tf)} ({ok / len(tf):.3f})")


if __name__ == "__main__":
    {"make": make, "score": score}[sys.argv[1]](Path(sys.argv[2]))
