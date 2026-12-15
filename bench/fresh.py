"""Score the unseen-document quiz: python3 bench/fresh.py DIR

DIR holds questions/<doc>.json (q, a), tokens.json (input tokens per condition) and
out/<cond>-<doc>.raw.txt, out/<cond>-<doc>.final.txt (lines "n: answer") and out/<cond>-<doc>.ledger
(characters fetched as text during the verify step, written by PIXEL_LEDGER).
"""
import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
tokens = json.loads((root / "tokens.json").read_text())
CONDS = ("none", "text", "exact", "adaptive", "dense")


def right(path: Path, qs) -> int | None:
    if not path.exists():
        return None
    got = dict(re.findall(r"^\s*(\d+)\s*[:.)]\s*(.*)$", path.read_text(), re.M))
    return sum(q["a"].replace(",", "").rstrip("%") in got.get(str(i), "").replace(",", "") for i, q in enumerate(qs, 1))


print(f"{'condition':10} {'read only':>10} {'after verify':>13} {'page or text tokens':>20} {'verify step tokens':>19} {'saving':>7}")
for c in CONDS:
    raw = fin = n = page = extra = 0
    seen = False
    for doc, tok in tokens.items():
        qs = json.loads((root / "questions" / f"{doc}.json").read_text())
        r = right(root / "out" / f"{c}-{doc}.raw.txt", qs)
        if r is None:
            continue
        seen = True
        f = right(root / "out" / f"{c}-{doc}.final.txt", qs)
        raw += r; fin += r if f is None else f; n += len(qs); page += tok.get(c, 0)
        led = root / "out" / f"{c}-{doc}.ledger"
        if led.exists():
            extra += round(sum(int(l.split("\t")[0]) for l in led.read_text().splitlines() if l.strip()) / 3.3)
    if seen:
        total = sum(t["text"] for t in tokens.values())
        save = f"{total / (page + extra):.2f}x" if page else ""
        print(f"{c:10} {raw:>6}/{n:<3} {fin:>9}/{n:<3} {page:>20} {extra:>19} {save:>7}")
