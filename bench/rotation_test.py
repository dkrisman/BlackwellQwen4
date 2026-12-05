#!/usr/bin/env python3
"""GDN-state (Mamba slot) prefix-cache test (ours, 2026-12-05).

rotation: N conversations, each a distinct ~128K document, take turns for R rounds (multi-turn, answers appended).
          Round 1 is cold; later rounds hit only if the conversation's GDN state survived (KV alone is not enough).
          Total KV (N x 128K) stays far below the pool, so misses come from Mamba slots / per-path cap.
edit:     one ~512K document, then the same document with a sentence changed at 50% depth: a mid-depth GDN
          checkpoint lets the second request reuse ~256K; without one it recomputes all.
Hit = TTFT < HIT_S. Usage: rotation_test.py BASE_URL [N] [ROUNDS]
"""
import glob, json, random, statistics, sys, time, urllib.request

BASE = sys.argv[1].rstrip("/")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 12
ROUNDS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
HIT_S = 1.5
DOCS = "\n\n".join(open(f, errors="ignore").read()
                   for f in sorted(glob.glob(__import__("os").environ.get("QWEN4_FILLER", "data/filler/**/*.txt"), recursive=True)))


def filler(tokens, salt):
    n = int(tokens * 3.02); t = DOCS
    while len(t) < n:
        t += "\n\n" + DOCS
    return f"[session {salt}]\n" + t[:n]


def ask(messages):
    b = {"model": "qwen4", "messages": messages, "max_tokens": 48, "stream": True, "temperature": 0.7, "top_p": 0.8,
         "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(b).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.time(); first = None; out = []; usage = {}
    with urllib.request.urlopen(r, timeout=1800) as h:
        for line in h:
            if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
                d = json.loads(line[6:]); usage = d.get("usage") or usage
                for c in d.get("choices") or []:
                    txt = (c.get("delta") or {}).get("content")
                    if txt:
                        first = first or time.time(); out.append(txt)
    return (first or time.time()) - t0, "".join(out), usage.get("prompt_tokens")


print(f"== rotation: {N} conversations x ~128K, {ROUNDS} rounds", flush=True)
convs = [[{"role": "user", "content": filler(128_000, random.getrandbits(48)) + "\n\nQuestion 1: what is this about? One sentence."}]
         for _ in range(N)]
for rnd in range(1, ROUNDS + 1):
    ttfts = []
    for i, m in enumerate(convs):
        if rnd > 1:
            m.append({"role": "user", "content": f"Question {rnd}: name one more detail. One sentence."})
        ttft, ans, pt = ask(m)
        m.append({"role": "assistant", "content": ans})
        ttfts.append(ttft)
    hits = sum(t < HIT_S for t in ttfts)
    print(f"round {rnd}: hits {hits}/{N}  median ttft {statistics.median(ttfts):.2f} s  max {max(ttfts):.2f} s  "
          f"(prompt ~{pt} tok)", flush=True)

print("== edit: ~512K document, then a sentence changed at 50% depth", flush=True)
doc = filler(512_000, random.getrandbits(48)); mid = len(doc) // 2
q = "\n\nWhat is the overall topic? One sentence."
t1, _, pt = ask([{"role": "user", "content": doc + q}])
t2, _, _ = ask([{"role": "user", "content": doc[:mid] + "\n\nEditor's note: this paragraph was revised.\n\n" + doc[mid:] + q}])
t3, _, _ = ask([{"role": "user", "content": doc + q}])
print(f"edit: cold {t1:.2f} s  edited@50% {t2:.2f} s ({t2 / t1:.0%} of cold)  unchanged repeat {t3:.2f} s  (prompt {pt} tok)",
      flush=True)
