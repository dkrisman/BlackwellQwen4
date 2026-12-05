#!/usr/bin/env python3
"""ViT grouping equivalence (2026-12-05): same 4 fresh 4096x4096 images per round, sent at once, greedy decoding with
logprobs. Run against a patched server with SGLANG_VIT_MAX_PATCHES=0 (stock single ViT call) and =65536 (one image
per ViT forward), then compare the two JSON outputs.
Usage: eqv.py BASE_URL OUT.json [ROUNDS]      |      eqv.py --compare A.json B.json
Fresh images per round (deterministic), then the same sets again; image set 0 is a warmup and is not compared. Server\nlogs (debug copy of the patched file) show the ViT items per call."""
import base64, concurrent.futures as cf, io, json, sys, time, urllib.request
from PIL import Image, ImageDraw, ImageFont

WORDS = ["APPLE", "RIVER", "TIGER", "CLOUD", "MAPLE", "STONE", "EAGLE", "FROST", "OCEAN", "CEDAR", "AMBER", "LUNAR"]
COLORS = [(250, 240, 200), (200, 230, 250), (230, 250, 210), (250, 215, 230)]
F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 300)


def image_url(rnd, i):
    im = Image.new("RGB", (4096, 4096), COLORS[i])
    ImageDraw.Draw(im).text((400, 1800), f"{WORDS[(rnd * 4 + i) % len(WORDS)]} {rnd * 10 + i + 11}", fill=(20, 20, 20), font=F)
    b = io.BytesIO(); im.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def ask(base, url):
    body = {"model": "qwen4", "temperature": 0, "max_tokens": 16, "logprobs": True, "top_logprobs": 5,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                      {"type": "text", "text": "Read the large text."}]}]}
    r = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(r, timeout=900) as h:
        d = json.load(h)
    c = d["choices"][0]
    return {"secs": round(time.time() - t0, 2), "text": c["message"]["content"],
            "tokens": [t["token"] for t in c["logprobs"]["content"]],
            "logprobs": [t["logprob"] for t in c["logprobs"]["content"]],
            "top": [[[x["token"], x["logprob"]] for x in t["top_logprobs"]] for t in c["logprobs"]["content"]]}


def run(base, out, rounds):
    res = []
    for k in range(2 * rounds):  # pass 2 repeats the same images (preprocessing cached -> they arrive together)
        rnd = k % rounds
        urls = [image_url(rnd, i) for i in range(4)]
        with cf.ThreadPoolExecutor(4) as ex:
            r = list(ex.map(lambda u: ask(base, u), urls))
        print(f"round {k} (images {rnd}): " + " | ".join(f"{x['secs']}s {x['text'][:24]!r}" for x in r), flush=True)
        res.append(r)
    json.dump(res, open(out, "w"), indent=1)


def compare(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    worst = 0.0; same = 0; n = 0
    for rnd in [r for r in range(min(len(A), len(B))) if r % (len(A) // 2) != 0]:  # skip warmup set 0 (both passes)
        for i, (x, y) in enumerate(zip(A[rnd], B[rnd])):
            n += 1; same += x["tokens"] == y["tokens"]
            d = max((abs(p - q) for p, q in zip(x["logprobs"], y["logprobs"])), default=0.0)
            worst = max(worst, d)
            print(f"round {rnd} img {i}: tokens {'same' if x['tokens'] == y['tokens'] else 'DIFF'}, "
                  f"max |dlogprob| {d:.4g}, {x['text'][:30]!r} vs {y['text'][:30]!r}")
    print(f"identical token sequences {same}/{n}; max |dlogprob| over chosen tokens {worst:.4g}")


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        run(sys.argv[1].rstrip("/"), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
