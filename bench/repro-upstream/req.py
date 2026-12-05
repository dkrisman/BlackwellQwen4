#!/usr/bin/env python3
"""Repro client (2026-12-05): text prompts of given approx token sizes, then N distinct max images in parallel.
Usage: req.py BASE_URL text 8,32,128   |   req.py BASE_URL images MEDIA_DIR N"""
import concurrent.futures as cf, glob, sys, time
sys.argv, args = sys.argv[:3], sys.argv[1:]
BASE = args[0]
exec(open(__file__.rsplit("/", 2)[0] + "/mm_test.py").read().split('show("small image"')[0].replace("BASE, D = sys.argv[1].rstrip(\"/\"), sys.argv[2]", "BASE, D = sys.argv[1].rstrip('/'), (sys.argv[2] if len(sys.argv) > 2 else '.')"))
if args[1] == "text":
    docs = "\n\n".join(open(f, errors="ignore").read() for f in sorted(glob.glob(__import__("os").environ.get("QWEN4_FILLER", "data/filler/**/*.txt"), recursive=True)))
    for k in [int(x) for x in args[2].split(",")]:
        t = docs[: k * 1000 * 3]
        try:
            r = ask(f"[{time.time()}]\n" + t + "\n\nSummarize the first paragraph in one sentence.", 30)
        except Exception as e:
            r = (None, f"ERR {e!r}", None)
        print(f"text ~{k}K tok: ttft {r[0]} prompt {r[2]}: {r[1][:160]}", flush=True)
else:
    D = args[2]; n = int(args[3])
    def one(name):
        try:
            return ask([img(name), txt("Read the large text.")], 30)
        except Exception as e:
            return None, f"ERR {e!r}", None
    print("single big.png:", one("big.png"), flush=True)
    t0 = time.time()
    with cf.ThreadPoolExecutor(n) as ex:
        res = list(ex.map(lambda i: one(f"big{i}.png"), range(n)))
    for i, r in enumerate(res):
        print(f"parallel #{i}: ttft {r[0]} prompt {r[2]}: {r[1][:160]}", flush=True)
    print(f"wall {time.time()-t0:.1f}s", flush=True)
