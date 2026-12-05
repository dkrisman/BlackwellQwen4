#!/usr/bin/env python3
"""Synthetic media for mm_test.py / mm_seq.py / mm_stress.py / mm_bench.py (ours, 2026-12-05).
Usage: mm_media.py OUT_DIR [--hd]  (--hd adds 1080p30 high-entropy clips for decode timing: n300.mp4, n120_0..3.mp4)
Images via PIL; videos encoded with the ffmpeg inside lmsysorg/sglang:qwen4 (host has none)."""
import os, subprocess, sys
from PIL import Image, ImageDraw, ImageFont

D = os.path.abspath(sys.argv[1]); F = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
font = lambda n: ImageFont.truetype(F, n)
cols = ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "magenta", "brown", "gray", "white", "pink"]


def card(w, h, text, bg, path, size, **kw):
    im = Image.new("RGB", (w, h), bg); ImageDraw.Draw(im).text((w // 2, h // 2), text, font=font(size), anchor="mm",
                                                               fill=kw.pop("fill", "black"), **kw)
    return im.save(path) if path else im


for sub in ("f10", "f120", "f600"):
    os.makedirs(f"{D}/{sub}", exist_ok=True)
card(512, 512, "BLUE 7", "red", f"{D}/small.png", 90)
im = card(4096, 4096, "ZEBRA 42", "white", None, 300)
ImageDraw.Draw(im).text((3500, 3900), "kiwi-913", fill="black", font=font(60), anchor="mm"); im.save(f"{D}/big.png")
for i, w in enumerate(["APPLE", "RIVER", "TIGER", "CLOUD"]):
    card(4096, 4096, f"{w} {i + 11}", (255, 255 - 40 * i, 255), f"{D}/big{i}.png", 300)
for s in range(10):
    card(640, 360, str(s + 1), cols[s], f"{D}/f10/{s:03d}.png", 200)
for s in range(12):
    card(1280, 720, f"SCENE {s + 1}", cols[s], f"{D}/f120/{s:03d}.png", 150)
for s in range(60):
    card(1280, 720, f"PART {s + 1}", ((s * 37) % 256, (s * 91) % 256, (s * 53) % 256), f"{D}/f600/{s:03d}.png", 150,
         fill="white", stroke_width=6, stroke_fill="black")
enc = " && ".join(f"ffmpeg -loglevel error -y -framerate {r} -i {d}/%03d.png -r 24 -pix_fmt yuv420p {o}"
                  for r, d, o in [(1, "f10", "v10.mp4"), (0.1, "f120", "v120.mp4"), (0.1, "f600", "v600.mp4")])
subprocess.run(["docker", "run", "--rm", "--memory", "4g", "-v", f"{D}:/w", "-w", "/w", "--entrypoint", "sh", "lmsysorg/sglang:qwen4",
                "-c", enc], check=True)
if "--hd" in sys.argv:  # testsrc2 + temporal noise = every frame new detail; x264 veryfast, like a camera upload
    hd = " && ".join(
        f"ffmpeg -loglevel error -y -f lavfi -i testsrc2=size=1920x1080:rate=30 -ss {o} -t {t} "
        f"-vf noise=alls=12:allf=t+u:all_seed={seed},hue=h={seed * 40} -c:v libx264 -preset veryfast -b:v {br} "
        f"-maxrate {br} -bufsize 2M -pix_fmt yuv420p {name}"  # bitrate cap keeps base64 requests < 64 MB-ish
        for name, t, o, seed, br in [("n300.mp4", 300, 0, 9, "1500k")] +
        [(f"n120_{i}.mp4", 120, 100 * i, i + 1, "2000k") for i in range(4)])
    subprocess.run(["docker", "run", "--rm", "--memory", "4g", "-v", f"{D}:/w", "-w", "/w", "--entrypoint", "sh", "lmsysorg/sglang:qwen4",
                    "-c", hd], check=True)
