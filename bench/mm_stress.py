#!/usr/bin/env python3
"""Multimodal worst case (ours, 2026-12-05): 4 distinct 4096^2 images + one 600 s 720p video (hits the video pixel cap)
at once, then a ~1M-token text prompt. Usage: mm_stress.py BASE_URL MEDIA_DIR (big0-3.png, v600.mp4 + mm_seq media)."""
import sys, concurrent.futures as cf
sys.argv = sys.argv[:3]
here = __file__.rsplit("/", 1)[0] if "/" in __file__ else "."
exec(open(f"{here}/mm_test.py").read().split('show("small image"')[0])
src = open(f"{here}/mm_seq.py").read()
exec("import glob, subprocess\ndef gpu" + src.split("def gpu", 1)[1].split("V = lambda")[0])
gpu("start")
with cf.ThreadPoolExecutor(5) as ex:
    fs = {f"max image {i}": ex.submit(ask, [img(f"big{i}.png"), txt("Read the large text.")], 30) for i in range(4)}
    fs["video 600 s"] = ex.submit(ask, [vid("v600.mp4"), txt("How many parts? Give the first and last part labels.")], 120)
    for k, f in fs.items():
        show(k, f.result())
gpu("burst")
exec("DOCS" + src.split("DOCS", 1)[1])
