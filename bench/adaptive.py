"""Rate allocation: spend pixels where the text is hard to guess.
Words are drawn at 7 px. Tokens a reader cannot guess (digits, codes, identifiers) are drawn at 10 px.
Both share one 9 px line pitch, because digits and capitals have no descenders."""
import random, re, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, "/home/user/pixel")
from pixel.optical import FONT
HERE = Path(__file__).parent; S = 560
N = "Mavrel Tosk Ilyane Brakk Odessa Quill Renwick Sato Umber Vexley Wren Yarrow Zane Calder Dunmore Esker Farrow Galt Hobb".split()
ADJ = "quarterly nightly partial final delayed routine urgent manual automated second".split()
SYS = "billing ingest search export login routing archive metrics cache payment".split()
TEAM = "platform storage identity growth reliability data".split()
DAY = "Monday Tuesday Wednesday Thursday Friday".split()
def code(r): return "".join(r.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(2)) + "-" + str(r.randint(100, 9999))
T = [
 lambda r: f"During the {r.choice(ADJ)} review of the {r.choice(SYS)} pipeline, {r.choice(N)} noted that the queue depth had drifted to {r.randint(120, 98000)} and asked the {r.choice(TEAM)} team to open ticket #{r.randint(10000, 99999)} before the {r.choice(DAY)} release.",
 lambda r: f"The {r.choice(SYS)} service was moved to host {code(r)} after {r.randint(2, 59)} failed health checks, and {r.choice(N)} confirmed that latency settled near {r.randint(11, 950)} ms once the {r.choice(ADJ)} backup had finished.",
 lambda r: f"{r.choice(N)} and {r.choice(N)} agreed that the {r.choice(ADJ)} rollout should wait until the {r.choice(TEAM)} team sets retry_{r.choice(SYS)}_ms to {r.randint(50, 90000)} and the error mask reads 0x{r.randint(0, 65535):04X} on every node.",
 lambda r: f"Nobody on the {r.choice(TEAM)} team could explain why the {r.choice(SYS)} job kept writing to bucket {code(r)}, so the {r.choice(ADJ)} cleanup was postponed and the budget was cut from {r.randint(1000, 99000)} to {r.randint(100, 999)} credits.",
]
def doc(seed, n):
    r = random.Random(seed); return [r.choice(T)(r) for _ in range(n)]
HOT = re.compile(r"\d|_|@|[a-z][A-Z]|[A-Z]{2}")
def page(name, seed, small, big, pitch):
    fs, fb = ImageFont.truetype(str(FONT), small), ImageFont.truetype(str(FONT), big)
    base = max(fs.getmetrics()[0], fb.getmetrics()[0] if big != small else 0)
    im = Image.new("L", (S, S), 255); d = ImageDraw.Draw(im); shown = []; y = 0; hot = tot = 0
    for l in doc(seed, 400):
        x = 0.0; cur = ""
        for tok in re.findall(r"\s+|\S+", l):
            h = big != small and HOT.search(tok); f = fb if h else fs
            w = f.getlength(tok)
            if x + w > S:
                shown.append(cur); cur = ""; x = 0.0; y += pitch
                if tok.isspace(): continue
            if y + pitch + 2 > S: break
            d.text((x, y + base - f.getmetrics()[0] - (1 if big != small and not h else 0)), tok, font=f, fill=0); x += w; cur += tok
            tot += len(tok); hot += len(tok) if HOT.search(tok) else 0
        if y + pitch + 2 > S: break
        shown.append(cur); y += pitch
    im.save(HERE / "blind" / f"{name}.png"); (HERE / "truth" / f"{name}.txt").write_text("\n".join(shown))
    print(f"{name}: {tot} chars, {tot/400:.1f} chars/token, hard-to-guess share {hot/tot:.0%}")
page("all7", 501, 7, 7, 8)
page("adaptive7-10", 502, 7, 10, 9)
page("all10", 503, 10, 10, 11)
