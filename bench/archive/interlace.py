import re, sys, textwrap
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, "/home/user/pixel"); sys.path.insert(0, "/home/user/pixel/bench")
from blind import doc
from pixel.optical import FONT
HERE = Path(__file__).parent; S = 560
for d in ("blind", "truth", "out"): (HERE / d).mkdir(exist_ok=True)
def lines_for(seed, cols, rows):
    out = []
    for l in doc(seed, cols * rows).split("\n"):
        out += textwrap.wrap(l, cols, drop_whitespace=False, replace_whitespace=False) or [""]
    return out[:rows]
def interlace(name, seed, px, pitch, inks):
    """Lines every `pitch` px, closer than the font is tall. Ink k of line i is i % len(inks)."""
    f = ImageFont.truetype(str(FONT), px); cols = int(S // f.getlength("M")); rows = (S - px - 3) // pitch + 1
    lines = lines_for(seed, cols, rows)
    layers = [Image.new("L", (S, S), 255) for _ in inks]
    for i, l in enumerate(lines):
        ImageDraw.Draw(layers[i % len(inks)]).text((0, i * pitch), l, font=f, fill=0)
    L = [np.asarray(x) for x in layers]
    if inks == "k": rgb = np.stack([L[0]] * 3, -1)
    elif inks == "rb": rgb = np.stack([L[1], np.minimum(L[0], L[1]), L[0]], -1)   # red ink kills G,B; blue ink kills R,G
    elif inks == "cmy": rgb = np.stack([L[0], L[1], L[2]], -1)                     # one layer per channel
    Image.fromarray(rgb.astype(np.uint8), "RGB").save(HERE / "blind" / f"{name}.png")
    (HERE / "truth" / f"{name}.txt").write_text("\n".join(lines))
    n = sum(map(len, lines)); print(f"{name}: {len(lines)} lines, {n} chars, {n/400:.1f} chars/token")
HOT = re.compile(r"\d|_|@|[a-z][A-Z]|[A-Z]{2}")
def adaptive(name, seed, small, big, lh):
    """Words small, hard-to-guess tokens (digits, codes, identifiers) big."""
    fs, fb = ImageFont.truetype(str(FONT), small), ImageFont.truetype(str(FONT), big)
    drop = fb.getmetrics()[0] - fs.getmetrics()[0]
    im = Image.new("L", (S, S), 255); d = ImageDraw.Draw(im); shown = []; y = 0
    for l in doc(seed, 20000).split("\n"):
        x = 0.0; cur = ""
        for tok in re.findall(r"\s+|\S+", l):
            f, dy = (fb, 0) if HOT.search(tok) else (fs, drop)
            w = f.getlength(tok)
            if x + w > S and not tok.isspace():
                shown.append(cur); cur = ""; x = 0.0; y += lh
            if y + lh > S: break
            d.text((x, y + dy), tok, font=f, fill=0); x += w; cur += tok
        if y + lh > S: break
        shown.append(cur); y += lh
    im.save(HERE / "blind" / f"{name}.png"); (HERE / "truth" / f"{name}.txt").write_text("\n".join(shown))
    n = sum(map(len, shown)); print(f"{name}: {len(shown)} lines, {n} chars, {n/400:.1f} chars/token")
interlace("black6", 7001, 10, 6, "k")
interlace("redblue6", 7002, 10, 6, "rb")
interlace("cmy4", 7003, 10, 4, "cmy")
adaptive("adaptive", 7004, 7, 10, 11)
