#!/usr/bin/env python3
"""Concurrent coding requests, engine-neutral (OpenAI chat API, streaming). Ours, 2026-12-10.

C parallel streams, each a different coding task (+ salt), thinking on / off, short prompt or ~32K tokens of source
code in front (agent-like). Per level: one warm-up wave (graph capture, JIT), then --reps measured waves.
  agg      all output tokens / wall (includes prefill, queueing and the tail where streams drop out)
  steady   output tokens / s between the last stream's first token and the first stream's end (all C decoding)
  per      mean per-stream decode tok/s; ttft p50 / max
Usage: codeconc.py BASE_URL LABEL OUT.jsonl [--conc 1,4,8,12,16,32] [--arms think,nothink,ctx] [--reps 2]
"""
import argparse, glob, json, random, statistics as st, threading, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument("base"); ap.add_argument("label"); ap.add_argument("out")
ap.add_argument("--conc", default="1,4,8,12,16,32"); ap.add_argument("--arms", default="think,nothink,ctx")
ap.add_argument("--reps", type=int, default=2); ap.add_argument("--max-tokens", type=int, default=2048)
ap.add_argument("--model", default="qwen4")
a = ap.parse_args()
TASKS = ["an LRU cache with TTL and O(1) operations in Python, thread-safe, with pytest tests",
 "a JSON parser from scratch in Rust with good error positions and unit tests",
 "a B-tree with insert, delete and range scan in C++20, with tests",
 "a token-bucket rate limiter middleware in Go with Redis and in-memory backends and table tests",
 "a regex engine (NFA simulation, groups, classes, quantifiers) in Python with tests",
 "a React + TypeScript data table with sorting, filtering, pagination and column resize",
 "a SQL query builder in TypeScript with joins, subqueries and parameter binding",
 "an async web crawler in Python with robots.txt, dedupe, retries and a SQLite store",
 "a raft leader election and log replication core in Go with a simulated network test",
 "a Markdown to HTML converter in JavaScript covering lists, tables and code blocks",
 "a diff tool (Myers algorithm) in C with unified output",
 "a cron expression parser and next-fire calculator in Java with JUnit tests",
 "a Kubernetes operator skeleton in Go that reconciles a Backup custom resource",
 "a simple garbage-collected Lisp interpreter in C",
 "a PyTorch training loop with mixed precision, gradient accumulation, checkpoints and resume",
 "a Bash deployment script with rollback, locking, logging and health checks"]
SRC = "\n\n".join(f"# file: {f.split('site-packages/')[-1]}\n" + open(f, errors="ignore").read()
                  for f in sorted(glob.glob("/usr/lib/python3*/**/*.py", recursive=True))[:700])
CPT = 3.9                       # chars per token for Python source; prompt_tokens is reported, so drift is visible
S = {True: {"temperature": 1.0, "top_p": .95, "top_k": 20}, False: {"temperature": .7, "top_p": .8, "top_k": 20}}


def req(i, arm):
    salt = random.getrandbits(48)
    text = f"[{salt}] Write {TASKS[i % len(TASKS)]}. Give complete, production-quality code."
    if arm == "ctx":
        n = int(32000 * CPT); o = random.randrange(0, len(SRC) - n)
        text = f"[{salt}] Source files of the project:\n\n{SRC[o:o + n]}\n\nFollowing this project's style, write " \
               f"{TASKS[i % len(TASKS)]}. Give complete, production-quality code."
    th = arm != "nothink"
    b = {"model": a.model, "messages": [{"role": "user", "content": text}], "max_tokens": a.max_tokens, "stream": True,
         "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": th}, **S[th]}
    r = urllib.request.Request(a.base.rstrip("/") + "/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); ev = []; u = {}; fin = None; chars = 0
    with urllib.request.urlopen(r, timeout=1800) as h:
        for l in h:
            if not l.startswith(b"data: ") or l.strip() == b"data: [DONE]": continue
            d = json.loads(l[6:]); u = d.get("usage") or u
            for c in d.get("choices") or []:
                fin = c.get("finish_reason") or fin; dl = c.get("delta") or {}
                n = len(dl.get("content") or "") + len(dl.get("reasoning_content") or dl.get("reasoning") or "")
                if n: ev.append((time.time(), n)); chars += n
    return dict(t0=t0, t1=time.time(), ev=ev, chars=chars, tok=u.get("completion_tokens", 0), ptok=u.get("prompt_tokens", 0), fin=fin)


def wave(c, arm):
    res = [None] * c; err = []
    def w(i):
        try: res[i] = req(i, arm)
        except Exception as e: err.append(repr(e)[:200])  # noqa: BLE001
    th = [threading.Thread(target=w, args=(i,)) for i in range(c)]
    [t.start() for t in th]; [t.join() for t in th]
    ok = [r for r in res if r and r["ev"] and r["tok"] > 1]
    if not ok: return dict(errors=err, ok=0)
    wall = max(r["t1"] for r in ok) - min(r["t0"] for r in ok)
    lo, hi = max(r["ev"][0][0] for r in ok), min(r["ev"][-1][0] for r in ok)
    # chars -> tokens by each stream's own ratio (engines chunk differently)
    win = sum(sum(n for t, n in r["ev"] if lo < t <= hi) * r["tok"] / r["chars"] for r in ok)
    tt = [r["ev"][0][0] - r["t0"] for r in ok]
    return dict(ok=len(ok), errors=err, agg=sum(r["tok"] for r in ok) / wall, steady=win / (hi - lo) if hi - lo > 1 else None,
                steady_s=hi - lo, per=st.mean([(r["tok"] - 1) / (r["ev"][-1][0] - r["ev"][0][0]) for r in ok if r["ev"][-1][0] > r["ev"][0][0]] or [0]),
                ttft50=st.median(tt), ttftmax=max(tt), wall=wall, tok=sum(r["tok"] for r in ok), ptok=st.mean(r["ptok"] for r in ok),
                length=sum(r["fin"] == "length" for r in ok))


out = open(a.out, "a")
for arm in a.arms.split(","):
    for c in map(int, a.conc.split(",")):
        rows = []
        for rep in range(-1, a.reps):
            r = dict(label=a.label, arm=arm, conc=c, rep=rep, time=time.strftime("%FT%T"), **wave(c, arm))
            out.write(json.dumps(r) + "\n"); out.flush()
            if rep >= 0 and r["ok"]: rows.append(r)
        m = lambda k: st.mean(x[k] for x in rows if x.get(k) is not None) if any(x.get(k) is not None for x in rows) else float("nan")
        if rows:
            print(f"{a.label} {arm:7} C={c:<2} agg {m('agg'):6.0f}  steady {m('steady'):6.0f}  per {m('per'):5.0f} t/s  ttft p50 {m('ttft50'):.2f} "
                  f"max {m('ttftmax'):.2f}s  prompt {m('ptok'):.0f}  ok {sum(x['ok'] for x in rows)}/{c * a.reps} err {sum(len(x['errors']) for x in rows)}", flush=True)
        else:
            print(f"{a.label} {arm} C={c} FAILED {r['errors'][:1]}", flush=True)
