#!/usr/bin/env python3
"""Repro: an audio part sent to a vision-language model without an audio encoder is dropped silently.

Server: python3 -m sglang.launch_server --model-path Qwen/Qwen3.8-27B-FP8 --context-length 32768
Client: python3 sglang_audio_drop_repro.py [http://127.0.0.1:30000]   (stdlib only)

Sends the same question four ways: text only, + input_audio (base64 WAV), + audio_url (WAV data URI), and + an image
(control). Expected on the bug: both audio requests return HTTP 200 with the same prompt_tokens as text only.
"""

import base64
import io
import json
import math
import struct
import sys
import urllib.error
import urllib.request
import wave
import zlib

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:30000").rstrip("/")
QUESTION = "Is there any audio attached to this message? If so, describe it in one sentence."


def wav_b64(seconds=3.0, rate=16000, freq=440.0):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", int(12000 * math.sin(2 * math.pi * freq * i / rate)))
                               for i in range(int(seconds * rate))))
    return base64.b64encode(buf.getvalue()).decode()


def png_b64(size=256):
    # solid red square, stdlib PNG encoder
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * size for _ in range(size))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return base64.b64encode(png).decode()


def model():
    with urllib.request.urlopen(BASE + "/v1/models", timeout=30) as r:
        return json.load(r)["data"][0]["id"]


def ask(label, extra_parts):
    content = extra_parts + [{"type": "text", "text": QUESTION}]
    body = {"model": MODEL, "temperature": 0, "max_tokens": 60,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            d = json.load(r)
        print(f"{label:12s} HTTP {r.status} prompt_tokens={d['usage']['prompt_tokens']:5d} "
              f"{d['choices'][0]['message']['content']!r}", flush=True)
    except urllib.error.HTTPError as e:
        print(f"{label:12s} HTTP {e.code} {e.read().decode()[:300]}", flush=True)


MODEL = model()
audio = wav_b64()
ask("text only", [])
ask("input_audio", [{"type": "input_audio", "input_audio": {"data": audio, "format": "wav"}}])
ask("audio_url", [{"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64," + audio}}])
ask("image", [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64()}}])
