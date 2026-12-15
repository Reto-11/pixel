"""Train the shipped small model: python3 bench/train_tinylm.py STEPS

Corpus (not committed): pstack markdown, seven research papers, and prose from the QuALITY dev file.
The three papers used in the unseen-document quiz are left out so the quiz stays a fair test.
"""
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from pixel.tinylm import TinyLM, ids_of  # noqa: E402

SCRATCH = Path("/tmp/claude-0/s/222651267549/scratchpad")
parts = [open(f, errors="replace").read() for f in sorted(glob.glob("/home/user/pstack/**/*.md", recursive=True))]
for name in ("autoenc", "crutch", "glyph", "jenq", "vist", "vtcbench", "transport"):
    parts.append((SCRATCH / "papers" / name / "paper.txt").read_text(errors="replace"))
seen, prose = set(), 0
for line in open(SCRATCH / "quality" / "QuALITY.v1.0.1.htmlstripped.dev", encoding="utf-8"):
    row = json.loads(line)
    if row["article_id"] not in seen and prose < 1_500_000:
        seen.add(row["article_id"]); parts.append(row["article"]); prose += len(row["article"])
text = "\n".join(" ".join(l.split()) for part in parts for l in part.split("\n") if l.strip())
print(len(text), "characters of training text", flush=True)
lm = TinyLM(width=96, heads=4, layers=2, context=64)
lm.train(ids_of(text), steps=int(sys.argv[1]), log=lambda s: print(s, flush=True))
lm.save()
print("saved", sum(v.size for v in lm.p.values()), "weights")
