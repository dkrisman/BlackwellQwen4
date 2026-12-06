#!/usr/bin/env python3
"""Summarize fa4vision-img.jsonl: median TTFT of the sequential sets, wall of the concurrent set, ok counts per arm."""
import json, statistics, collections
rows = [json.loads(l) for l in open("/srv/qwen4/results/fa4vision-img.jsonl")]
g = collections.defaultdict(list)
for r in rows:
    g[(r["arm"], r["test"])].append(r)
tests = ["img 1024 x3 sequential", "img 2048 x3 sequential", "img 4096 x3 sequential", "img 4096 x4 concurrent",
         "3 images (512+2048+4096) in one request"]
print("arm".ljust(26), " | ".join(t.split(" (")[0][:22].ljust(22) for t in tests))
for a in sorted({r["arm"] for r in rows}):
    cells = []
    for t in tests:
        rs = g.get((a, t), [])
        if not rs:
            cells.append("-"); continue
        v = rs[0]["wall"] if "concurrent" in t else statistics.median(r["ttft"] for r in rs if r["ttft"] is not None)
        cells.append(f"{v} ({sum(r['ok'] for r in rs)}/{len(rs)})")
    print(a.ljust(26), " | ".join(c.ljust(22) for c in cells))
