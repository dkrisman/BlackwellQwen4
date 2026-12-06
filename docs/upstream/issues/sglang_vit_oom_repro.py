#!/usr/bin/env python3
"""Repro: concurrent large images OOM the scheduler in one batched ViT forward.

Server: python3 -m sglang.launch_server --model-path Qwen/Qwen3.8-27B-FP8 \
            --context-length 262144 --mem-fraction-static 0.91
Client: python3 sglang_vit_oom_repro.py [http://127.0.0.1:30000]   (needs Pillow)

1. one ~200K-token text request, 2. one 4096x4096 image alone, 3. four distinct 4096x4096 images at once,
4. steps 2-3 again. Expected on the bug: the 4 parallel requests return HTTP 500 and the server exits.
"""

import base64
import io
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw, ImageFont

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:30000").rstrip("/")
WORDS = ["ZEBRA 42", "APPLE 11", "RIVER 12", "TIGER 13", "CLOUD 14"]
COLORS = [(255, 255, 255), (250, 240, 200), (200, 230, 250), (230, 250, 210), (250, 215, 230)]


def model():
    with urllib.request.urlopen(BASE + "/v1/models", timeout=30) as r:
        return json.load(r)["data"][0]["id"]


def image(i):
    # 4096x4096 = 256x256 patches of 16 px = 65,536 pre-merge patches, ~16.4K prompt tokens
    im = Image.new("RGB", (4096, 4096), COLORS[i])
    ImageDraw.Draw(im).text((2048, 2048), WORDS[i], fill=(20, 20, 20), anchor="mm",
                            font=ImageFont.load_default(size=400))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def ask(content, max_tokens=30):
    body = {"model": MODEL, "temperature": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            d = json.load(r)
        return f"{time.time() - t0:6.1f}s prompt={d['usage']['prompt_tokens']} {d['choices'][0]['message']['content']!r}"
    except Exception as e:
        return f"{time.time() - t0:6.1f}s ERROR {e!r}"


def ask_image(url):
    return ask([{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "Read the large text."}])


MODEL = model()
long_text = "\n".join(f"Record {i}: the quick brown fox jumps over the lazy dog near river bank {i % 97}."
                      for i in range(9000))
print("long text:", ask(long_text + "\n\nHow many records are there? Answer with a number.", 8), flush=True)
images = [image(i) for i in range(5)]
for rnd in (1, 2):
    print(f"round {rnd} single:", ask_image(images[0]), flush=True)
    with ThreadPoolExecutor(4) as ex:
        for i, r in enumerate(ex.map(ask_image, images[1:])):
            print(f"round {rnd} parallel {i}:", r, flush=True)
try:
    urllib.request.urlopen(BASE + "/health", timeout=10)
    print("server alive")
except Exception as e:
    print(f"server not responding: {e!r}")
