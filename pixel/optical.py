"""Render text as dense pages that a vision model reads directly.

A page costs ceil(w/28) * ceil(h/28) tokens whatever is drawn on it, so the saving is
the number of characters that fit in a 28x28 patch and still read back correctly.
"""
import math
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .tokens import PATCH, TIERS, image_tokens

FONT = Path(__file__).parent / "fonts" / "DejaVuSansMono-Bold.ttf"
NEWLINE = "¶"  # pilcrow marks a source newline in flow mode


@dataclass(frozen=True)
class Preset:
    px: int  # font size
    line: int  # line height in px
    note: str


# Accuracy notes come from bench/RESULTS.md.
PRESETS = {
    "exact": Preset(10, 11, "random digits and codes read back 100% in the blind test"),
    "balanced": Preset(9, 10, "98.9% of random digits and codes read back"),
    "dense": Preset(7, 8, "95% of random digits and codes read back: gist only, verify anything exact"),
}
# Adaptive layout: guessable words small, unguessable tokens at the exact size, one shared line pitch.
ADAPTIVE = (7, 10, 9)  # word px, hard-token px, line pitch px
HARD = re.compile(r"\d|_|@|[a-z][A-Z]|[A-Z]{2}|[/\\\\]|\.\w")  # digits, identifiers, acronyms, paths, dotted names
PAGES = {"standard": (1092, 1120), "hires": (1932, 1932)}


@dataclass(frozen=True)
class Page:
    image: Image.Image
    first_line: int
    last_line: int

    @property
    def tokens(self) -> int:
        return image_tokens(*self.image.size)


def _rows(src: list[str], body: int, numbers: int, gutter: int) -> list[tuple[int, str]]:
    rows = []
    for n, line in enumerate(src, 1):
        parts = textwrap.wrap(line, body, drop_whitespace=False, replace_whitespace=False, subsequent_indent=" ") or [""]
        for i, part in enumerate(parts):
            show = numbers and i == 0 and (n % numbers == 0 or n == 1)
            rows.append((n, (str(n).rjust(gutter - 1) + " " if show else " " * gutter) + part))
    return rows


def render(text: str, preset: str = "balanced", tier: str = "standard", numbers: int = 5,
           max_cols: int = 100, flow: bool = False, page: tuple[int, int] | None = None) -> list[Page]:
    """Lay text out in newspaper columns, read top to bottom then left to right.

    numbers: print the source line number every N lines (0 = off).
    flow: join lines with a pilcrow so every row is full. Densest, but drops line numbers.
    """
    p = PRESETS[preset]
    font = ImageFont.truetype(str(FONT), p.px)
    adv = font.getlength("M")
    width, height = page or PAGES[tier]
    assert max(width, height) <= TIERS[tier][0] and image_tokens(width, height) <= TIERS[tier][1]
    src = text.expandtabs(2).split("\n")
    if src and src[-1] == "":
        src.pop()
    page_chars = int(width // adv)
    if flow:
        joined = (NEWLINE).join(l.rstrip() for l in src)
        rows = [(0, joined[i : i + page_chars]) for i in range(0, len(joined), page_chars)]
        gutter, body = 0, page_chars
    else:
        gutter = len(str(len(src))) + 1 if numbers else 0
        lengths = sorted(len(l) for l in src) or [1]
        typical = lengths[int(len(lengths) * 0.9)]  # wrap the longest tenth instead of widening every column
        body = max(20, min(max_cols, typical, page_chars - gutter))
        rows = _rows(src, body, numbers, gutter)
    col_px = math.ceil((gutter + body) * adv)
    gap = math.ceil(2 * adv)
    cols_per_page = max(1, (width + gap) // (col_px + gap))
    rows_per_col = height // p.line
    per_page = cols_per_page * rows_per_col
    pages = []
    for start in range(0, len(rows), per_page):
        chunk = rows[start : start + per_page]
        per_col = rows_per_col
        if len(chunk) < per_page:  # last page: balance the columns so the crop is tight
            per_col = min(rows_per_col, max(-(-len(chunk) // cols_per_page), min(len(chunk), 3 * PATCH // p.line)))
        used_cols = -(-len(chunk) // per_col)
        w = min(width, -(-(used_cols * (col_px + gap) - gap) // PATCH) * PATCH)
        h = min(height, -(-(min(len(chunk), per_col) * p.line + 2) // PATCH) * PATCH)
        im = Image.new("L", (w, h), 255)
        d = ImageDraw.Draw(im)
        for i, (_, s) in enumerate(chunk):
            c, r = divmod(i, per_col)
            x = c * (col_px + gap)
            if r == 0 and c:
                d.line((x - gap // 2, 0, x - gap // 2, h), fill=170)
            d.text((x, r * p.line), s, font=font, fill=0)
        pages.append(Page(im, chunk[0][0], chunk[-1][0]))
    return pages


def adaptive_tokens(text: str) -> list[str]:
    """The pieces render_adaptive lays out: runs of spaces and runs of anything else, newlines as pilcrows."""
    src = text.expandtabs(2).split("\n")
    if src and src[-1] == "":
        src.pop()
    return re.findall(r"\s+|\S+", (NEWLINE + " ").join(l.rstrip() for l in src))


def render_adaptive(text: str, tier: str = "standard", page: tuple[int, int] | None = None,
                    flags: list[bool] | None = None) -> list[Page]:
    """Spend pixels where the text is hard to guess.

    A reader recovers ordinary words from context at 7 px, but misreads digits and codes there.
    So words are drawn at 7 px and tokens matching HARD at 10 px. Digits and capitals have no
    descenders, which lets both sizes share a 9 px line pitch. Lines flow edge to edge, with a
    pilcrow for each source newline.
    """
    small_px, big_px, pitch = ADAPTIVE
    small, big = ImageFont.truetype(str(FONT), small_px), ImageFont.truetype(str(FONT), big_px)
    base = big.getmetrics()[0]
    drop = base - small.getmetrics()[0] - 1
    width, height = page or PAGES[tier]
    rows_per_page = (height - 4) // pitch
    rows: list[list[tuple[float, str, bool]]] = [[]]
    x = 0.0
    for n, tok in enumerate(adaptive_tokens(text)):
        hard = bool(HARD.search(tok)) if flags is None else flags[n]  # flags: one per token, True draws it large
        font = big if hard else small
        while tok:
            fit = tok
            while font.getlength(fit) > width - x and len(fit) > 1 and x == 0:
                fit = fit[:-1]  # a token wider than the page is split
            if font.getlength(fit) > width - x:
                rows.append([])
                x = 0.0
                if tok.isspace():
                    break
                continue
            rows[-1].append((x, fit, hard))
            x += font.getlength(fit)
            tok = tok[len(fit):]
    pages = []
    for start in range(0, len(rows), rows_per_page):
        chunk = rows[start : start + rows_per_page]
        h = min(height, -(-(len(chunk) * pitch + 4) // PATCH) * PATCH)
        im = Image.new("L", (width, h), 255)
        d = ImageDraw.Draw(im)
        for r, row in enumerate(chunk):
            for px, s, hard in row:
                d.text((px, r * pitch + (0 if hard else drop)), s, font=big if hard else small, fill=0)
        pages.append(Page(im, 0, 0))
    return pages
