import argparse
import contextlib
import io
import os
import re
import sys
from pathlib import Path

from PIL import Image

from . import calibrate, optical, skip, wordpx
from .tinylm import TinyLM
from .tokens import DEFAULT_CHARS_PER_TOKEN, count_text_tokens, estimate_text_tokens, image_tokens

Image.MAX_IMAGE_PIXELS = None


ADAPTIVE_NOTE = "words at 7 px, numbers and codes at 10 px; about 5% of numbers and codes misread in blind tests, so run `pixel verify` on what you write"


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


def _load(path: str) -> str:
    """Text of a packed image, or of a plain text file."""
    with open(path, "rb") as f:
        packed = f.read(8) == b"\x89PNG\r\n\x1a\n"
    return wordpx.decode(Image.open(path)) if packed else Path(path).read_text()


def _describe(text: str, width: int) -> str:
    """One line saying what a file is: its frontmatter description, else its first heading or line."""
    m = re.search(r"^description:\s*[\"']?(.+?)[\"']?\s*$", text[:4000], re.M)
    line = m.group(1) if m else next((l.lstrip("# ").strip() for l in text.split("\n") if l.strip(" -#")), "")
    return line if len(line) <= width else line[: width - 1].rsplit(" ", 1)[0] + "\u2026"


def cmd_index(args):
    """A pointer per file: path, size, and one line on what it holds."""
    root = Path(args.dir)
    files = sorted(p for g in args.glob for p in root.glob(g) if p.is_file())
    total = 0
    rows = []
    for p in files:
        text = p.read_text(errors="replace")
        t = estimate_text_tokens(text, args.chars_per_token)
        total += t
        rows.append(f"{p.relative_to(root)}  ~{t}t  {_describe(text, args.width)}")
    body = "\n".join(rows)
    print(f"# {len(files)} files under {root}, ~{total} tokens if all were loaded. "
          f"Fetch with: pixel outline PATH, pixel read PATH --lines A:B, pixel read PATH --grep RE")
    print(body)
    idx = estimate_text_tokens(body, args.chars_per_token)
    print(f"index ~{idx} tokens vs ~{total} for everything: {total / max(idx, 1):.1f}x smaller", file=sys.stderr)


def cmd_outline(args):
    """Headings and definitions with line numbers, so a reader can fetch one section."""
    lines = _load(args.file).split("\n")
    marks = [i for i, l in enumerate(lines) if re.match(r"#{1,6} |(async )?def |class |function |export ", l)]
    for n, i in enumerate(marks):
        end = marks[n + 1] if n + 1 < len(marks) else len(lines)
        print(f"{i + 1}:{end}  {lines[i][:90]}")
    if not marks:
        print(f"1:{len(lines)}  (no headings)")


def cmd_read(args):
    text = _load(args.image)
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
    adaptive = args.preset == "adaptive"
    args.flow = args.flow or adaptive or args.skip
    shown = skip.encode(text, TinyLM.load(), args.tau).display if args.skip else text
    pages = optical.render_adaptive(shown, args.tier) if adaptive else optical.render(shown, args.preset, args.tier, args.numbers, flow=args.flow)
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
          f"Preset {args.preset}: {ADAPTIVE_NOTE if adaptive else optical.PRESETS[args.preset].note}."
          + (f" Skip coding left out {1 - len(shown) / len(text):.0%} of the characters: tell the reader the text is abbreviated and numbers are exact." if args.skip else ""))


def cmd_bench(args):
    print(f"{'file':32} {'chars':>8} {'text tok':>9} | " + " | ".join(f"{p + ('+flow' if f else ''):>14}" for p in optical.PRESETS for f in (False, True)) + f" | {'adaptive':>14} | {'word px':>8}")
    for src in args.files:
        text = Path(src).read_text()
        t, _ = _text_tokens(text, args)
        cells = []
        for p in optical.PRESETS:
            for flow in (False, True):
                v = sum(pg.tokens for pg in optical.render(text, p, args.tier, flow=flow))
                cells.append(f"{v:>7} {t / v:5.2f}x")
        v = sum(pg.tokens for pg in optical.render_adaptive(text, args.tier))
        cells.append(f"{v:>7} {t / v:5.2f}x")
        wp = wordpx.encode(text)
        cells.append(f"{image_tokens(*wp.size):>8}")
        print(f"{Path(src).name[:32]:32} {len(text):>8} {t:>9} | " + " | ".join(cells))
    print("Each optical cell is image tokens and the reduction against text tokens. "
          "word px is what the lossless image would cost as an image: a model cannot read it by sight, only `pixel read` can.")


def cmd_skip(args):
    text = _load(args.file)
    c = skip.encode(text, TinyLM.load(), args.tau, args.lead)
    out = c.coded if args.coded else c.display
    Path(args.out).write_text(out) if args.out else sys.stdout.write(out)
    print(f"{len(text)} chars -> {len(c.display)} shown ({len(text) / len(c.display):.2f}x), {len(c.coded)} with escape marks "
          f"({len(text) / len(c.coded):.2f}x, restores exactly); {c.skipped} left out, {c.escapes} wrong guesses marked",
          file=sys.stderr)


def cmd_unskip(args):
    sys.stdout.write(skip.decode(Path(args.file).read_text(), TinyLM.load(), args.tau, args.lead))


def cmd_verify(args):
    answer = sys.stdin.read() if args.answer == "-" else Path(args.answer).read_text()
    source = "\n".join(_load(f) for f in args.sources)
    checked, bad = len(set(calibrate.hard_tokens(answer))), calibrate.missing(answer, source)
    for t in bad:
        print(f"NOT IN SOURCE: {t}")
    print(f"{checked} numbers, codes and identifiers checked, {len(bad)} not found in the source."
          + (" Fetch each with `pixel read SOURCE --grep` and correct it." if bad else ""))
    return 1 if bad else 0


def cmd_calibrate(args):
    root = Path(args.dir)
    if args.action == "make":
        for name in calibrate.make(root, args.seed):
            print(f"read {root / 'blind' / (name + '.png')} and write what it says to {root / 'out' / (name + '.txt')}")
        print("Use a fresh session of the model under test for each page, with no access to truth/. Then: pixel calibrate score DIR")
        return
    rows = calibrate.score(root)
    if not rows:
        sys.exit(f"no transcriptions in {root / 'out'}")
    print(f"{'preset':10} {'runs':>4} {'chars/token':>11} {'words right':>12} {'numbers+codes right':>20} {'misreads a source check catches':>32}")
    for c, r in rows.items():
        caught = f"{r['caught']}/{r['wrong']}" if r["wrong"] else "none to catch"
        print(f"{c:10} {r['runs']:>4} {r['chars'] / r['runs'] / 400:>11.1f} {r['words_ok'] / r['words']:>12.1%} "
              f"{r['hard_ok']}/{r['hard']:<5} {r['hard_ok'] / r['hard']:>9.1%} {caught:>32}")
    pick = calibrate.recommend(rows)
    print(f"recommended: {pick}" + ("" if pick == "text" else ", with `pixel verify` on anything you write")
          + f" (needs {calibrate.MIN_HARD:.0%} of numbers and codes and {calibrate.MIN_WORDS:.0%} of words read right)")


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
    p.add_argument("image", help="packed image or plain text file"); p.add_argument("--lines", help="A:B, 1-based inclusive"); p.add_argument("--grep")
    p.add_argument("-C", "--context", type=int, default=0); p.add_argument("--stat", action="store_true"); p.set_defaults(fn=cmd_read)
    p = sub.add_parser("index", parents=[tok], help="one pointer line per file, to load instead of the files")
    p.add_argument("dir"); p.add_argument("--glob", action="append", default=None); p.add_argument("--width", type=int, default=90)
    p.set_defaults(fn=cmd_index)
    p = sub.add_parser("outline", help="section headings with line ranges")
    p.add_argument("file"); p.set_defaults(fn=cmd_outline)
    p = sub.add_parser("render", parents=[tok], help="pages a vision model reads directly")
    p.add_argument("file"); p.add_argument("-o", "--out"); p.add_argument("--preset", choices=[*optical.PRESETS, "adaptive"], default="exact")
    p.add_argument("--flow", action="store_true", help="fill every row; newlines become pilcrows, no line numbers")
    p.add_argument("--skip", action="store_true", help="first leave out letters the small built-in model can restore (implies --flow)")
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--numbers", type=int, default=5); p.set_defaults(fn=cmd_render)
    p = sub.add_parser("skip", help="leave out the characters a small built-in model can restore")
    p.add_argument("file"); p.add_argument("-o", "--out"); p.add_argument("--coded", action="store_true", help="keep escape marks so `unskip` restores the original exactly")
    p.add_argument("--tau", type=float, default=0.5); p.add_argument("--lead", type=int, default=1, help="characters at the start of each word that are never left out")
    p.set_defaults(fn=cmd_skip)
    p = sub.add_parser("unskip", help="restore the original from `skip --coded` output")
    p.add_argument("file"); p.add_argument("--tau", type=float, default=0.5); p.add_argument("--lead", type=int, default=1); p.set_defaults(fn=cmd_unskip)
    p = sub.add_parser("verify", help="check every number, code and identifier in an answer against the source text")
    p.add_argument("answer", help="file with what you wrote, or - for stdin"); p.add_argument("sources", nargs="+", help="packed images or text files")
    p.set_defaults(fn=cmd_verify)
    p = sub.add_parser("calibrate", help="test whether a model can read the pages, and which preset to use")
    p.add_argument("action", choices=["make", "score"]); p.add_argument("dir"); p.add_argument("--seed", type=int, default=1)
    p.set_defaults(fn=cmd_calibrate)
    p = sub.add_parser("bench", parents=[tok], help="token table for files")
    p.add_argument("files", nargs="+"); p.set_defaults(fn=cmd_bench)
    args = ap.parse_args(argv)
    if getattr(args, "glob", 1) is None:
        args.glob = ["**/*.md"]
    ledger = os.environ.get("PIXEL_LEDGER")  # when set, log how many characters each command printed
    if not ledger:
        return args.fn(args)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = args.fn(args)
    sys.stdout.write(buf.getvalue())
    with open(ledger, "a") as f:
        f.write(f"{len(buf.getvalue())}\t{' '.join(sys.argv[1:] if argv is None else argv)}\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())
