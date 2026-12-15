"""QuALITY reading comprehension: plain text against rendered pages.

  python3 bench/quality.py make DEVFILE DIR --articles 4    writes text, page images, questions and the key
  python3 bench/quality.py score DIR

A reader gets DIR/<cond>/<id>... plus DIR/questions/<id>.txt and writes DIR/out/<cond>-<id>.txt
with one line per question, "number letter".
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from pixel import optical  # noqa: E402
from pixel.tokens import estimate_text_tokens  # noqa: E402

CONDS = ("text", "exact", "adaptive")


def make(args):
    root = Path(args.dir)
    seen, picked = set(), []
    for line in open(args.dev, encoding="utf-8"):
        row = json.loads(line)
        if row["article_id"] in seen:
            continue
        seen.add(row["article_id"])
        picked.append(row)
    random.Random(args.seed).shuffle(picked)
    meta = {}
    for d in (*CONDS, "questions", "out"):
        (root / d).mkdir(parents=True, exist_ok=True)
    for row in picked[: args.articles]:
        aid = row["article_id"]
        text = re.sub(r"\n\s*\n+", "\n", row["article"]).strip()
        text = "\n".join(" ".join(l.split()) for l in text.split("\n"))
        (root / "text" / f"{aid}.txt").write_text(text)
        tokens = {"text": estimate_text_tokens(text)}
        for cond, pages in (("exact", optical.render(text, "exact", flow=True)), ("adaptive", optical.render_adaptive(text))):
            for i, p in enumerate(pages, 1):
                p.image.save(root / cond / f"{aid}-p{i}.png")
            tokens[cond] = sum(p.tokens for p in pages)
        qs, key = [], []
        for n, q in enumerate(row["questions"], 1):
            opts = "\n".join(f"  {'ABCD'[i]}. {o}" for i, o in enumerate(q["options"]))
            qs.append(f"{n}. {q['question']}\n{opts}")
            key.append("ABCD"[q["gold_label"] - 1])
        (root / "questions" / f"{aid}.txt").write_text("\n\n".join(qs) + "\n")
        meta[aid] = {"title": row["title"], "key": key, "tokens": tokens, "chars": len(text)}
        print(aid, row["title"], len(key), "questions", tokens)
    (root / "key.json").write_text(json.dumps(meta, indent=1))


def score(args):
    root = Path(args.dir)
    meta = json.loads((root / "key.json").read_text())
    total = {c: [0, 0, 0] for c in CONDS}
    print(f"{'article':8} " + " ".join(f"{c:>22}" for c in CONDS))
    for aid, m in meta.items():
        cells = []
        for c in CONDS:
            f = root / "out" / f"{c}-{aid}.txt"
            if not f.exists():
                cells.append(f"{'missing':>22}")
                continue
            got = dict(re.findall(r"^\s*(\d+)\W+([ABCD])\b", f.read_text(), re.M))
            ok = sum(got.get(str(i)) == k for i, k in enumerate(m["key"], 1))
            total[c][0] += ok; total[c][1] += len(m["key"]); total[c][2] += m["tokens"][c]
            cells.append(f"{ok:>3}/{len(m['key']):<3} {m['tokens'][c]:>6} tokens  ")
        print(f"{aid:8} " + " ".join(cells))
    print(f"{'all':8} " + " ".join(f"{t[0]:>3}/{t[1]:<3} {t[2]:>6} tokens  " if t[1] else f"{'':22}" for t in total.values()))
    for c, t in total.items():
        if t[1]:
            print(f"{c}: {t[0] / t[1]:.1%} correct, {total['text'][2] / t[2] if t[2] else 0:.2f}x fewer input tokens than text")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("dev"); m.add_argument("dir"); m.add_argument("--articles", type=int, default=4)
    m.add_argument("--seed", type=int, default=7); m.set_defaults(fn=make)
    s = sub.add_parser("score"); s.add_argument("dir"); s.set_defaults(fn=score)
    a = ap.parse_args(); a.fn(a)
