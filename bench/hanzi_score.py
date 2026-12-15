import sys, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from blind import lev
H = Path(sys.argv[1]); M = 3755
for t in sorted((H / "truth").glob("*.txt")):
    g = H / "out" / t.name
    if not g.exists(): print(t.stem, "pending"); continue
    a = "".join(t.read_text().split()); b = "".join(g.read_text().split())
    e = min(1.0, lev(a, b) / len(a)); n = len(a) / 400
    info = 0 if e >= 1 - 1 / M else math.log2(M) + (e * math.log2(e / (M - 1)) if e else 0) + ((1 - e) * math.log2(1 - e) if e < 1 else 0)
    print(f"{t.stem}: {len(a)} chars, got {len(b)}, correct {1 - e:.3f}, {n:.1f} chars/token, about {n * max(info, 0):.0f} bits/token delivered")
