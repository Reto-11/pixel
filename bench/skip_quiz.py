"""Score the quiz on skip-coded documents: python3 bench/skip_quiz.py DIR

DIR/meta.json maps "<doc>-t<tau*10>" to sizes; answers are DIR/out/<text|page>-<key>.raw.txt.
Questions come from the unseen-document quiz in bench/runs/2026-12-16-fresh.
"""
import json
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
Q = Path(__file__).parent / "runs" / "2026-12-16-fresh" / "questions"
meta = json.loads((root / "meta.json").read_text())
rows = {}
for key, m in meta.items():
    doc, tau = key.rsplit("-t", 1)
    qs = json.loads((Q / f"{doc}.json").read_text())
    for form in ("text", "page"):
        f = root / "out" / f"{form}-{key}.raw.txt"
        if not f.exists():
            continue
        got = dict(re.findall(r"^\s*(\d+)\s*[:.)]\s*(.*)$", f.read_text(), re.M))
        ok = sum(q["a"].replace(",", "").rstrip("%") in got.get(str(i), "").replace(",", "") for i, q in enumerate(qs, 1))
        r = rows.setdefault((form, tau), dict(ok=0, n=0, chars=0, shown=0, page=0, orig=0))
        r["ok"] += ok; r["n"] += len(qs); r["chars"] += m["chars"]; r["shown"] += m["shown"]; r["page"] += m["page_tokens"]; r["orig"] += m["text_tokens_original"]
print(f"{'form':6} {'tau':>4} {'correct':>8} {'characters shown':>17} {'page tokens':>12} {'saving against plain text':>26}")
for (form, tau), r in sorted(rows.items()):
    save = f"{r['orig'] / r['page']:.2f}x" if form == "page" else "not measurable here"
    print(f"{form:6} {int(tau) / 10:>4} {r['ok']:>4}/{r['n']:<3} {r['shown'] / r['chars']:>16.0%} {r['page'] if form == 'page' else '':>12} {save:>26}")
