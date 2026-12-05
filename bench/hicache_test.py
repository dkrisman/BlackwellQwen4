#!/usr/bin/env python3
"""HiCache functional test (ours, 2026-12-04): does a prefix evicted from Device KV come back from host RAM?
A (128K) cold -> A again (device hit) -> flood N x ~900K distinct prompts (evicts A from the device pool)
-> A again: a host hit reloads KV + GDN state (fast TTFT); a miss recomputes (~cold TTFT).
Usage: hicache_test.py BASE_URL FLOOD   (FLOOD = N x 900K, or sizes in K: 900,900,300)"""
import glob, json, random, sys, time, urllib.request
BASE = sys.argv[1].rstrip("/"); ARG = sys.argv[2] if len(sys.argv) > 2 else "4"
# FLOOD = N (N x 900K) or comma-separated sizes in K, e.g. 900,900,300: overflows the device Mamba slots (level 3 =
# one ~33 MB GDN state per 8K chunk) while the KV stays on device -> tests the GDN state host reload alone.
SIZES = [int(x) for x in ARG.split(",")] if "," in ARG else [900] * int(ARG)
DOCS = "\n\n".join(open(f, errors="ignore").read() for f in sorted(glob.glob(__import__("os").environ.get("QWEN4_FILLER", "data/filler/**/*.txt"), recursive=True)))
def filler(tokens, salt):
    n = int(tokens * 3.02); t = DOCS
    while len(t) < n: t += "\n\n" + DOCS
    return f"[session {salt}]\n" + t[:n]
def ask(text, label):
    b = {"model": "qwen4", "messages": [{"role": "user", "content": text + "\n\nSummarize in one sentence."}],
         "max_tokens": 16, "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); first = None; usage = {}
    with urllib.request.urlopen(r, timeout=1800) as h:
        for line in h:
            if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
                d = json.loads(line[6:]); usage = d.get("usage") or usage
                if not first and any((c.get("delta") or {}).get("content") for c in d.get("choices") or []): first = time.time()
    ttft = (first or time.time()) - t0
    det = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    print(f"{label:<28} ttft {ttft:6.2f} s  prompt {usage.get('prompt_tokens')}  cached {det}", flush=True)
    return ttft
ROOT = BASE[:-3] if BASE.endswith("/v1") else BASE
KEYS = ("hicache_host_mamba_used_states", "hicache_host_used_tokens", "hicache_backup_tokens_total",
        "load_back_tokens_total", "evicted_tokens_total", "mamba_used_tokens", "hicache_dropped_tokens_total")
def snap(label):  # the HiCache counters prove where a hit came from (device vs host load-back)
    try:
        m = urllib.request.urlopen(ROOT + "/metrics", timeout=10).read().decode().splitlines()
    except Exception as e:  # noqa: BLE001
        print(f"  metrics error {e!r}"); return
    vals = {}
    for line in m:
        for k in KEYS:
            if line.startswith("sglang:" + k) and not line.startswith("#"):
                vals[k] = vals.get(k, 0.0) + float(line.rsplit(" ", 1)[1])
    print(f"  [{label}] " + "  ".join(f"{k}={v:.0f}" for k, v in vals.items()), flush=True)
A = filler(128_000, random.getrandbits(48))
ask(A, "A cold")
ask(A, "A repeat (device)"); snap("before flood")
for i, k in enumerate(SIZES):
    ask(filler(k * 1000, random.getrandbits(48)), f"flood {i + 1}/{len(SIZES)} (~{k}K)")
snap("after flood")
ask(A, "A after flood (host?)"); snap("after A")
