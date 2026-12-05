#!/usr/bin/env python3
"""Multimodal memory sequence (ours, 2026-12-05): fresh boot -> 120 s video -> max image -> 4 parallel max images ->
120 s video -> ~1M-token text prompt -> short text. Prints scheduler/tokenizer GPU MiB after each step.
Usage: mm_seq.py BASE_URL MEDIA_DIR (media as mm_test.py)."""
import glob, subprocess, sys, concurrent.futures as cf
sys.argv = sys.argv[:3]
exec(open(__file__.replace("mm_seq.py", "mm_test.py")).read().split('show("small image"')[0])


def gpu(label):
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=process_name,used_memory", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout
    tot = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True,
                         text=True).stdout.strip()
    procs = "; ".join(l for l in q.splitlines() if "sglang" in l or "python" in l)
    print(f"    gpu after {label}: total {tot} | {procs}", flush=True)


V = lambda: [vid("v120.mp4"), txt("How many scenes are there? List each scene label in order.")]
gpu("boot")
show("video 120 s (fresh)", ask(V(), 250)); gpu("video")
show("max image", ask([img("big.png"), txt("Read all text in the image, including any small text.")])); gpu("image")
with cf.ThreadPoolExecutor(4) as ex:
    fs = [ex.submit(ask, [img("big.png"), txt(f"Request {i}: read the large text.")], 30) for i in range(4)]
    for i, f in enumerate(fs):
        show(f"4x max image #{i}", f.result())
gpu("4x image")
show("video 120 s (after images)", ask(V(), 250)); gpu("video 2")
DOCS = "\n\n".join(open(f, errors="ignore").read()
                   for f in sorted(glob.glob(__import__("os").environ.get("QWEN4_FILLER", "data/filler/**/*.txt"), recursive=True)))
t = DOCS
while len(t) < 1_000_000 * 3.02:
    t += "\n\n" + DOCS
t = t[:int(1_000_000 * 3.0)]
mid = len(t) // 2
t = t[:mid] + "\n\nThe secret passphrase is MANGO-7714.\n\n" + t[mid:]
show("1M text", ask(t + "\n\nWhat is the secret passphrase? Answer only the passphrase.", 20)); gpu("1M")
show("text", ask("What is 17*23? Answer only the number.", 20))
