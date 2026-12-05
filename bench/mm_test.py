#!/usr/bin/env python3
"""Multimodal smoke test (ours, 2026-12-05): image / max-size image / video / long video / 4 parallel max images /
audio (expect rejection) / repeat image (prefix cache). Usage: mm_test.py BASE_URL MEDIA_DIR
MEDIA_DIR holds small.png (BLUE 7 on red), big.png (4096^2: ZEBRA 42 + small kiwi-913), v10.mp4 (1..10, 1 s each),
v120.mp4 (SCENE 1..12, 10 s each)."""
import base64, concurrent.futures as cf, json, sys, time, urllib.error, urllib.request

BASE, D = sys.argv[1].rstrip("/"), sys.argv[2]


def url(name, mime):
    return f"data:{mime};base64," + base64.b64encode(open(f"{D}/{name}", "rb").read()).decode()


def ask(content, max_tokens=120):
    b = {"model": "qwen4", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
         "stream": True, "stream_options": {"include_usage": True}, "temperature": 0.2,
         "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(b).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.time(); first = None; out = []; usage = {}
    try:
        with urllib.request.urlopen(r, timeout=900) as h:
            for line in h:
                if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
                    d = json.loads(line[6:]); usage = d.get("usage") or usage
                    for c in d.get("choices") or []:
                        t = (c.get("delta") or {}).get("content")
                        if t:
                            first = first or time.time(); out.append(t)
    except urllib.error.HTTPError as e:
        return None, f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}", None
    return (first or time.time()) - t0, "".join(out).strip().replace("\n", " "), usage.get("prompt_tokens")


def show(label, res):
    ttft, ans, pt = res
    print(f"[{label}] ttft {ttft if ttft is None else round(ttft, 2)} s, prompt {pt} tok: {ans[:260]}", flush=True)


img = lambda n: {"type": "image_url", "image_url": {"url": url(n, "image/png")}}
vid = lambda n: {"type": "video_url", "video_url": {"url": url(n, "video/mp4")}}
txt = lambda t: {"type": "text", "text": t}

show("small image", ask([img("small.png"), txt("What text is written and what is the background color?")]))
show("small image repeat", ask([img("small.png"), txt("What text is written and what is the background color?")]))
show("max image", ask([img("big.png"), txt("Read all text in the image, including any small text.")]))
show("video 10 s", ask([vid("v10.mp4"), txt("List the numbers shown, in order, with each background color.")], 250))
show("video 120 s", ask([vid("v120.mp4"), txt("How many scenes are there? List each scene label in order.")], 250))
with cf.ThreadPoolExecutor(4) as ex:
    futs = [ex.submit(ask, [img("big.png"), txt(f"Request {i}: read the large text.")], 30) for i in range(4)]
    for i, f in enumerate(futs):
        show(f"4x max image #{i}", f.result())
show("audio", ask([{"type": "input_audio", "input_audio": {"data": base64.b64encode(b"\0" * 32000).decode(),
                                                           "format": "wav"}}, txt("Transcribe.")]))
show("text after mm", ask("What is 17*23? Answer only the number."))
