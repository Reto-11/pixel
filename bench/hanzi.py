import random, math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
HERE = Path(__file__).parent; S = 560
L1 = [bytes([r, c]).decode("gb2312") for r in range(0xB0, 0xD8) for c in range(0xA1, 0xFF) if not (r == 0xD7 and c > 0xF9)]
print(len(L1), "common hanzi,", round(math.log2(len(L1)), 2), "bits each when random")
def page(name, font, px, seed):
    r = random.Random(seed); n = S // px
    lines = ["".join(r.choice(L1) for _ in range(n)) for _ in range(n)]
    im = Image.new("L", (S, S), 255); d = ImageDraw.Draw(im)
    asc = font.getbbox("国")[1]
    for i, l in enumerate(lines):
        for j, ch in enumerate(l): d.text((j * px, i * px - asc), ch, font=font, fill=0)
    im.save(HERE / "blind" / f"{name}.png"); (HERE / "truth" / f"{name}.txt").write_text("\n".join(lines))
    print(name, n * n, "chars", round(n * n / 400, 1), "chars/token", round(n * n / 400 * math.log2(len(L1))), "bits/token")
def noto(px):
    f = ImageFont.truetype(str(HERE / "NotoSansSC[wght].ttf"), px); f.set_variation_by_axes([500]); return f
for i, px in enumerate([9, 10, 12, 14]): page(f"noto{px}", noto(px), px, 9000 + i)
page("wqy12", ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 12, index=1), 12, 9010)
