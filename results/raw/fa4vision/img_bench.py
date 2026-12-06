#!/usr/bin/env python3
"""Image TTFT bench for the vision attention A/B (2026-12-06). Every timed image is new to the server (unique text),
so no embedding / prefix cache hit. Warmup first (512^2 + one 4096^2) so first-shape costs (JIT, autotune) are excluded.
Usage: img_bench.py BASE_URL LABEL OUT_JSONL. Host PIL; reuses ask() from mm_test.py."""
import base64, concurrent.futures as cf, io, json, random, sys, time
from PIL import Image, ImageDraw, ImageFont

BASE, LABEL, OUT = sys.argv[1:4]
here = __file__.rsplit("/", 1)[0]
sys.argv = [sys.argv[0], BASE, "/srv/qwen4/mm-media"]
exec(open(f"{here}/../mm_test.py").read().split('show("small image"')[0])  # ask/txt
F = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
WORDS = ["APPLE", "RIVER", "TIGER", "CLOUD", "MANGO", "ROBOT", "LEMON", "PIANO", "CANDLE", "SPIDER", "ORBIT", "WALRUS"]
rng = random.Random(LABEL)


def card(side):
    word = f"{rng.choice(WORDS)} {rng.randint(10, 99)}"
    im = Image.new("RGB", (side, side), (255, rng.randint(150, 255), 255))
    ImageDraw.Draw(im).text((side // 2, side // 2), word, font=ImageFont.truetype(F, side // 14), anchor="mm", fill="black")
    b = io.BytesIO(); im.save(b, "PNG")
    return word, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}}


def run(name, items, parallel=False):
    jobs = [([img for _, img in it] + [txt("Read the large text in each image. Reply with the text only.")], 30)
            for it in items]
    t0 = time.time()
    with cf.ThreadPoolExecutor(len(jobs) if parallel else 1) as ex:
        res = list(ex.map(lambda j: ask(*j), jobs))
    wall = round(time.time() - t0, 2)
    for i, ((ttft, ans, pt), it) in enumerate(zip(res, items)):
        ok = all(w.split()[0] in (ans or "").upper() and w.split()[1] in (ans or "") for w, _ in it)
        rec = dict(arm=LABEL, test=name, i=i, ttft=ttft and round(ttft, 2), wall=wall, prompt=pt, ok=ok, answer=(ans or "")[:80])
        print(json.dumps(rec), flush=True); open(OUT, "a").write(json.dumps(rec) + "\n")


run("warmup", [[card(512)], [card(4096)]])
for side in (1024, 2048, 4096):
    run(f"img {side} x3 sequential", [[card(side)] for _ in range(3)])
run("img 4096 x4 concurrent", [[card(4096)] for _ in range(4)], parallel=True)
run("3 images (512+2048+4096) in one request", [[card(512), card(2048), card(4096)]])
