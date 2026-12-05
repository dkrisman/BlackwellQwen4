#!/usr/bin/env python3
"""Engine-neutral Qwen4 serving bench (OpenAI chat API, streaming), same client for vLLM / SGLang / TokenSpeed.

Phases (each appends JSON rows to OUT, phase name in "phase"):
  func   reasoning split (thinking on), thinking off, tool call non-streaming + streaming (parsed, JSON args)
  decode c=1 decode tok/s + TTFT on story/code/math, thinking off and on, Qwen-recommended sampling per mode
  depth  prefill tok/s + decode tok/s after a prompt of N tokens (8K .. ~1M), salted so no prefix-cache hits;
         at 128K the same prompt is sent twice more to time a prefix-cache hit
  needle passphrase at 50% depth of a ~1M prompt (correctness of the full window)
  conc   aggregate output tok/s at C parallel streams (thinking off)
  spec   /metrics lines mentioning spec/accept/draft, before and after (accept length per engine)

Usage: qwen4bench.py BASE_URL LABEL OUT.jsonl [--phases func,decode,depth,needle,conc] [--depths 8,32,...]
BASE_URL ends in /v1. Stdlib only.
"""
import argparse, glob, json, random, re, threading, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("base"); ap.add_argument("label"); ap.add_argument("out")
ap.add_argument("--model", default="qwen4")
ap.add_argument("--phases", default="func,decode,depth,needle,conc")
ap.add_argument("--depths", default="8,32,128,256,512,1000", help="prompt sizes in K tokens (1000 = ~1M)")
ap.add_argument("--conc", default="1,4,8,16")
ap.add_argument("--max-tokens", type=int, default=1024)
ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--chars-per-token", type=float, default=3.02)  # AA-LCR filler measured 3.03 (vLLM run 2026-12-04)
a = ap.parse_args()
BASE = a.base.rstrip("/")
ROOT = BASE[:-3] if BASE.endswith("/v1") else BASE
DOCS = "\n\n".join(open(f, errors="ignore").read()
                   for f in sorted(glob.glob(__import__("os").environ.get("QWEN4_FILLER", "data/filler/**/*.txt"), recursive=True)))
ON = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0}
OFF = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5}
PROMPTS = {
    "story": "Write a 700-word short story about a lighthouse keeper.",
    "code": "Write a Python function that parses ISO 8601 durations, with pytest tests.",
    "math": "Prove that there are infinitely many primes congruent to 3 mod 4. Be rigorous and complete.",
}
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
        "required": ["city", "unit"]}}}]
out = open(a.out, "a")


def emit(row):
    row = {"label": a.label, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **row}
    out.write(json.dumps(row) + "\n"); out.flush()
    return row


def body(text, max_tokens, thinking, stream=True, **extra):
    b = {"model": a.model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
         "stream": stream, "chat_template_kwargs": {"enable_thinking": thinking}, **(ON if thinking else OFF), **extra}
    if stream:
        b["stream_options"] = {"include_usage": True}
    return b


def post(path, b, timeout=3600):
    req = urllib.request.Request(BASE + path, data=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def stream(b):
    """-> dict(ttft, decode_tps, prompt/completion tokens, content, reasoning, tool_calls, finish)."""
    t0 = time.time(); t_first = None; usage = None; content = []; reasoning = []; tools = {}; finish = None
    with post("/chat/completions", b) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            for c in d.get("choices") or []:
                finish = c.get("finish_reason") or finish
                dl = c.get("delta") or {}
                rc = dl.get("reasoning_content") or dl.get("reasoning") or ""
                if dl.get("content") or rc or dl.get("tool_calls"):
                    t_first = t_first or time.time()
                content.append(dl.get("content") or ""); reasoning.append(rc)
                for tc in dl.get("tool_calls") or []:
                    s = tools.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                    f = tc.get("function") or {}
                    s["name"] += f.get("name") or ""; s["arguments"] += f.get("arguments") or ""
    t1 = time.time(); n = (usage or {}).get("completion_tokens", 0)
    return dict(ttft=(t_first or t1) - t0, decode_tps=(n - 1) / (t1 - t_first) if t_first and n > 1 and t1 > t_first else 0.0,
                prompt_tokens=(usage or {}).get("prompt_tokens", 0), completion_tokens=n, wall=t1 - t0,
                content="".join(content), reasoning="".join(reasoning), tool_calls=list(tools.values()), finish=finish)


def garbage(text):
    w = text.split()
    return (not text.strip()) or (len(w) > 20 and len(set(w[-200:])) < 5)


def metrics():
    try:
        with urllib.request.urlopen(ROOT + "/metrics", timeout=10) as r:
            return [l for l in r.read().decode().splitlines()
                    if not l.startswith("#") and re.search(r"spec|accept|draft", l, re.I)]
    except Exception as e:  # noqa: BLE001
        return [f"metrics error: {e!r}"]


def filler(n_tokens, salt):
    chars = int(n_tokens * a.chars_per_token)
    text = DOCS
    while len(text) < chars:
        text += "\n\n" + DOCS
    return f"[session {salt}]\n" + text[:chars]


def phase_func():
    r = stream(body("What is 17 * 23? Answer with the number.", 2048, True))
    emit(dict(phase="func", test="reasoning_split", ok=bool(r["reasoning"].strip()) and "391" in r["content"],
              reasoning_chars=len(r["reasoning"]), content=r["content"][-200:], finish=r["finish"]))
    r = stream(body("What is 17 * 23? Answer with the number.", 512, False))
    emit(dict(phase="func", test="thinking_off", ok=not r["reasoning"].strip() and "391" in r["content"],
              reasoning_chars=len(r["reasoning"]), content=r["content"][-200:], finish=r["finish"]))
    q = "What's the weather in Boston right now, in fahrenheit? Use the tool."
    for mode in ("nonstream", "stream"):
        try:
            if mode == "stream":
                r = stream(body(q, 2048, True, tools=TOOLS, tool_choice="auto"))
                calls = r["tool_calls"]; finish = r["finish"]
            else:
                with post("/chat/completions", body(q, 2048, True, stream=False, tools=TOOLS, tool_choice="auto")) as h:
                    m = json.loads(h.read())["choices"][0]
                calls = [tc["function"] for tc in m["message"].get("tool_calls") or []]; finish = m.get("finish_reason")
            args = json.loads(calls[0]["arguments"]) if calls else {}
            ok = bool(calls) and calls[0]["name"] == "get_weather" and "boston" in str(args.get("city", "")).lower() \
                and args.get("unit") == "fahrenheit"
            emit(dict(phase="func", test=f"tool_{mode}", ok=ok, calls=calls, finish=finish))
        except Exception as e:  # noqa: BLE001
            emit(dict(phase="func", test=f"tool_{mode}", ok=False, error=repr(e)[:400]))
    for row in [x for x in open(a.out) if '"phase": "func"' in x and a.label in x][-4:]:
        d = json.loads(row); print(f"{a.label} func {d['test']}: {'OK' if d['ok'] else 'FAIL'}", flush=True)


def phase_decode():
    for think in (False, True):
        for name, text in PROMPTS.items():
            for rep in range(a.reps):
                r = stream(body(text, a.max_tokens, think))
                g = garbage(r["content"] + r["reasoning"])
                emit(dict(phase="decode", prompt=name, thinking=think, rep=rep, garbage=g,
                          **{k: r[k] for k in ("ttft", "decode_tps", "prompt_tokens", "completion_tokens", "wall", "finish")}))
                print(f"{a.label} decode {name} think={think}#{rep}: ttft {r['ttft']:.2f}s decode {r['decode_tps']:.1f} t/s "
                      f"({r['completion_tokens']} tok){' GARBAGE' if g else ''}", flush=True)


def phase_depth():
    for k in [int(x) for x in a.depths.split(",")]:
        n = min(k * 1000, 1_000_000)  # ~1M while staying under 1,048,576 with template + output
        text = filler(n, random.getrandbits(48)) + "\n\nSummarize the material above in 5 bullets."
        reps = 3 if k == 128 else 1
        for rep in range(reps):
            try:
                r = stream(body(text, 512, False))
            except Exception as e:  # noqa: BLE001
                emit(dict(phase="depth", depth_k=k, rep=rep, error=repr(e)[:400])); print(f"{a.label} depth {k}K: ERROR {e!r}"[:300]); break
            pre = r["prompt_tokens"] / max(r["ttft"], 1e-6)
            emit(dict(phase="depth", depth_k=k, rep=rep, cached=rep > 0, prefill_tps=pre, garbage=garbage(r["content"]),
                      **{x: r[x] for x in ("ttft", "decode_tps", "prompt_tokens", "completion_tokens", "finish")}))
            print(f"{a.label} depth {k}K{' (cache hit)' if rep else ''}: {r['prompt_tokens']} tok, ttft {r['ttft']:.1f}s "
                  f"prefill {pre:.0f} t/s, decode {r['decode_tps']:.1f} t/s", flush=True)


def phase_needle():
    words = ["amber", "falcon", "quartz", "willow", "harbor", "cobalt", "meadow", "ember", "summit", "lantern"]
    secret = f"{random.choice(words)}-{random.choice(words)}-{random.randint(100, 999)}"
    hay = filler(1_000_000, random.getrandbits(48))
    mid = len(hay) // 2
    text = hay[:mid] + f"\n\nThe secret passphrase is {secret}.\n\n" + hay[mid:] + \
        "\n\nWhat is the secret passphrase mentioned in the material above? Reply with the passphrase only."
    try:
        r = stream(body(text, 64, False))
        ok = secret in r["content"]
        emit(dict(phase="needle", ok=ok, secret=secret, answer=r["content"][:200], prompt_tokens=r["prompt_tokens"],
                  ttft=r["ttft"]))
        print(f"{a.label} needle @{r['prompt_tokens']} tok: {'OK' if ok else 'FAIL'} ({r['content'][:60]!r})", flush=True)
    except Exception as e:  # noqa: BLE001
        emit(dict(phase="needle", ok=False, error=repr(e)[:400])); print(f"{a.label} needle ERROR {e!r}"[:300])


def phase_conc():
    for c in [int(x) for x in a.conc.split(",")]:
        res = [None] * c
        def w(i):
            res[i] = stream(body(PROMPTS["story"] + f" (variant {i})", 1024, False))
        t0 = time.time(); th = [threading.Thread(target=w, args=(i,)) for i in range(c)]
        [t.start() for t in th]; [t.join() for t in th]
        wall = time.time() - t0; tok = sum(r["completion_tokens"] for r in res)
        r = emit(dict(phase="conc", conc=c, agg_tps=tok / wall, per_stream_tps=sum(x["decode_tps"] for x in res) / c,
                      tokens=tok, wall=wall, garbage=sum(garbage(x["content"]) for x in res)))
        print(f"{a.label} conc {c}: aggregate {r['agg_tps']:.0f} t/s, per stream {r['per_stream_tps']:.1f} t/s", flush=True)


stream(body("Say hi.", 16, False))  # warmup
emit(dict(phase="spec", when="before", lines=metrics()))
for p in a.phases.split(","):
    globals()["phase_" + p]()
emit(dict(phase="spec", when="after", lines=metrics()))
