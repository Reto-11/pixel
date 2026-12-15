import argparse
import re
import sys
from pathlib import Path

from PIL import Image

from . import optical, wordpx
from .tokens import DEFAULT_CHARS_PER_TOKEN, count_text_tokens, estimate_text_tokens, image_tokens

Image.MAX_IMAGE_PIXELS = None


def _text_tokens(text: str, args) -> tuple[int, str]:
    if args.model:
        return count_text_tokens(text, args.model), f"counted by {args.model}"
    return estimate_text_tokens(text, args.chars_per_token), f"estimated at {args.chars_per_token} chars/token"


def cmd_pack(args):
    for src in args.files:
        text = Path(src).read_text()
        out = Path(args.out) if args.out and len(args.files) == 1 else Path(src + ".px.png")
        im = wordpx.encode(text)
        im.save(out, optimize=True)
        if wordpx.decode(Image.open(out)) != text:
            sys.exit(f"{out}: round trip failed")
        print(f"{out}  {wordpx.word_count(im)} words in {im.width}x{im.height} px, "
              f"{out.stat().st_size} bytes (source {len(text.encode())} bytes), round trip verified")


def cmd_read(args):
    text = wordpx.decode(Image.open(args.image))
    lines = text.split("\n")
    if args.stat:
        print(f"{len(lines)} lines, {len(wordpx.split(text))} words, {len(text)} chars")
        return
    keep = range(len(lines))
    if args.lines:
        a, _, b = args.lines.partition(":")
        keep = range(int(a or 1) - 1, min(int(b or a or len(lines)), len(lines)))
    if args.grep:
        pat = re.compile(args.grep)
        hits = [i for i in keep if pat.search(lines[i])]
        keep = sorted({j for i in hits for j in range(max(0, i - args.context), min(len(lines), i + args.context + 1))})
    numbered = args.grep or args.lines
    if not numbered:
        sys.stdout.write(text)
        return
    for i in keep:
        print(f"{i + 1}:{lines[i]}" if numbered else lines[i])


def cmd_render(args):
    text = Path(args.file).read_text()
    pages = optical.render(text, args.preset, args.tier, args.numbers, flow=args.flow)
    out = Path(args.out or args.file + ".pages")
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("page-*.png"):
        old.unlink()
    total = 0
    for i, p in enumerate(pages, 1):
        path = out / f"page-{i:03}.png"
        p.image.save(path, optimize=True)
        total += p.tokens
        span = "" if args.flow else f"  lines {p.first_line}-{p.last_line}"
        print(f"{path}  {p.image.width}x{p.image.height}  {p.tokens} tokens{span}")
    t, how = _text_tokens(text, args)
    print(f"text {t} tokens ({how}) -> {total} image tokens: {t / total:.2f}x fewer. "
          f"Preset {args.preset}: {optical.PRESETS[args.preset].note}.")


def cmd_bench(args):
    print(f"{'file':32} {'chars':>8} {'text tok':>9} | " + " | ".join(f"{p + ('+flow' if f else ''):>14}" for p in optical.PRESETS for f in (False, True)) + f" | {'word px':>8}")
    for src in args.files:
        text = Path(src).read_text()
        t, _ = _text_tokens(text, args)
        cells = []
        for p in optical.PRESETS:
            for flow in (False, True):
                v = sum(pg.tokens for pg in optical.render(text, p, args.tier, flow=flow))
                cells.append(f"{v:>7} {t / v:5.2f}x")
        wp = wordpx.encode(text)
        cells.append(f"{image_tokens(*wp.size):>8}")
        print(f"{Path(src).name[:32]:32} {len(text):>8} {t:>9} | " + " | ".join(cells))
    print("Each optical cell is image tokens and the reduction against text tokens. "
          "word px is what the lossless image would cost as an image: a model cannot read it by sight, only `pixel read` can.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pixel", description="Words as pixels, text as pages.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    tok = argparse.ArgumentParser(add_help=False)
    tok.add_argument("--model", help="count text tokens exactly with this Claude model (needs API credentials)")
    tok.add_argument("--chars-per-token", type=float, default=DEFAULT_CHARS_PER_TOKEN)
    tok.add_argument("--tier", choices=optical.PAGES, default="standard", help="hires needs Claude 4.7 or later")

    p = sub.add_parser("pack", help="lossless: one pixel per word")
    p.add_argument("files", nargs="+"); p.add_argument("-o", "--out"); p.set_defaults(fn=cmd_pack)
    p = sub.add_parser("read", help="decode a packed image, whole or in slices")
    p.add_argument("image"); p.add_argument("--lines", help="A:B, 1-based inclusive"); p.add_argument("--grep")
    p.add_argument("-C", "--context", type=int, default=0); p.add_argument("--stat", action="store_true"); p.set_defaults(fn=cmd_read)
    p = sub.add_parser("render", parents=[tok], help="pages a vision model reads directly")
    p.add_argument("file"); p.add_argument("-o", "--out"); p.add_argument("--preset", choices=optical.PRESETS, default="exact")
    p.add_argument("--flow", action="store_true", help="fill every row; newlines become pilcrows, no line numbers")
    p.add_argument("--numbers", type=int, default=5); p.set_defaults(fn=cmd_render)
    p = sub.add_parser("bench", parents=[tok], help="token table for files")
    p.add_argument("files", nargs="+"); p.set_defaults(fn=cmd_bench)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
