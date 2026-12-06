#!/usr/bin/env python3
"""ViT CUDA graph memory series (2026-12-06). Sends 24 images of distinct sizes (each a new ViT graph key on stock
main), then 4 repeats of seen sizes, then the 120 s video; logs per-process GPU MiB (nvidia-smi, host /proc comm)
after every request. Usage: vgmem.py BASE_URL LABEL OUT_JSONL. Reuses ask()/txt()/vid() from ../../mm_test.py."""
import base64, io, json, random, subprocess, sys, time
from PIL import Image, ImageDraw, ImageFont

BASE, LABEL, OUT = sys.argv[1:4]
here = __file__.rsplit("/", 1)[0]
sys.argv = [sys.argv[0], BASE, "<bench>/mm-media"]
exec(open(f"{here}/../../mm_test.py").read().split('show("small image"')[0])  # url/ask/txt/vid
F = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
WORDS = ["APPLE", "RIVER", "TIGER", "CLOUD", "MANGO", "ROBOT", "LEMON", "PIANO", "CANDLE", "SPIDER", "ORBIT", "WALRUS"]
rng = random.Random("vgmem")  # same images in every arm -> answers comparable across arms


def gpu():
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    mem = {}
    for line in out.strip().splitlines():
        pid, mib = (s.strip() for s in line.split(","))
        try:
            name = open(f"/proc/{pid}/comm").read().strip()
        except OSError:
            name = pid
        mem[name] = mem.get(name, 0) + int(mib)
    free = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip())
    return mem, free


def card(w, h):
    word = f"{rng.choice(WORDS)} {rng.randint(10, 99)}"
    im = Image.new("RGB", (w, h), (255, rng.randint(150, 255), 255))
    ImageDraw.Draw(im).text((w // 2, h // 2), word, font=ImageFont.truetype(F, min(w, h) // 8), anchor="mm", fill="black")
    b = io.BytesIO(); im.save(b, "PNG")
    return word, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}}


def safe_ask(content, max_tokens):
    try:
        return ask(content, max_tokens)
    except Exception as e:  # noqa: BLE001 - connection refused after a crash, etc.
        return None, f"ERR {e!r}"[:200], None


def log(test, ttft, ans, pt, ok, want=None):
    mem, free = gpu()
    rec = dict(arm=LABEL, test=test, want=want, ttft=ttft and round(ttft, 2), prompt=pt, ok=ok, answer=(ans or "")[:60],
               gpu_mib=mem, free_mib=free)
    print(json.dumps(rec), flush=True); open(OUT, "a").write(json.dumps(rec) + "\n")


def image(w, h):
    word, img = card(w, h)
    ttft, ans, pt = safe_ask([img, txt("Read the large text in the image. Reply with the text only.")], 30)
    a = (ans or "").upper()
    log(f"img {w}x{h}", ttft, ans, pt, word.split()[0] in a and word.split()[1] in a, word)


log("boot", None, None, None, None)
sizes = [(320 + 64 * i, 2048 - 64 * i) if i % 2 else (320 + 64 * i, 320 + 48 * i) for i in range(24)]
for w, h in sizes:
    image(w, h)
for w, h in sizes[:4]:
    image(w, h)  # repeats: same graph keys, no new capture expected
ttft, ans, pt = safe_ask([vid("v120.mp4"), txt("How many scenes are there? List each scene label in order.")], 250)
log("video 120 s", ttft, ans, pt, bool(ans) and "12" in ans)
image(1024, 1024)  # after the video: server still healthy?
