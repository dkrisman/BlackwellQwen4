#!/usr/bin/env python3
"""Summarize vgmem.jsonl per arm (2026-12-06): scheduler / tokenizer (non-scheduler, non-desktop) GPU MiB at boot, after the 24 distinct sizes,
after the repeats; free MiB before the video; video result; image answers ok; median TTFT of the <=1024^2-pixel images
(graph-eligible in every arm). Usage: vgsum.py [JSONL]."""
import json, statistics, sys

J = sys.argv[1] if len(sys.argv) > 1 else "<bench>/results/vgmem.jsonl"
arms = {}
for line in open(J):
    r = json.loads(line); arms.setdefault(r["arm"], []).append(r)


DESKTOP = {"gnome-remote-de", "rustdesk", "Xorg", "gnome-shell", "Xwayland"}


def split(g):  # (scheduler, everything else in the container = tokenizer / detokenizer)
    sched = sum(v for k, v in g.items() if k.startswith("sglang::schedul"))
    rest = sum(v for k, v in g.items() if not k.startswith("sglang::schedul") and k not in DESKTOP)
    return sched, rest


print("| arm | sched boot / after 24 sizes / after repeats GiB | tokenizer after video GiB | free before video GiB "
      "| video 120 s | image after video | images ok | median TTFT small imgs s |")
print("|---|---|---|---|---|---|---|---|")
for arm, rs in arms.items():
    by = {r["test"]: r for r in rs}
    imgs = [r for r in rs if r["test"].startswith("img")]
    boot, a24, arep = rs[0], imgs[23] if len(imgs) > 23 else imgs[-1], imgs[27] if len(imgs) > 27 else imgs[-1]
    vid = by.get("video 120 s"); after = imgs[-1] if vid and imgs[-1] is not a24 else None
    small = [r["ttft"] for r in imgs[:28] if r["ttft"] and eval(r["test"][4:].replace("x", "*")) <= 1024 * 1024]
    gib = lambda m: f"{m / 1024:.1f}"
    vs = "missing" if not vid else (f"ok {vid['ttft']} s" if vid["ok"] else f"FAIL {vid['answer'][:40]}")
    print(f"| {arm} | {gib(split(boot['gpu_mib'])[0])} / {gib(split(a24['gpu_mib'])[0])} / {gib(split(arep['gpu_mib'])[0])}"
          f" | {gib(split(vid['gpu_mib'])[1]) if vid else '-'} | {gib(arep['free_mib'])} | {vs}"
          f" | {('served' if not after['answer'].startswith(('HTTP', 'ERR')) else 'FAIL') if after else '-'}"
          f" | {sum(bool(r['ok']) for r in imgs)}/{len(imgs)} | {round(statistics.median(small), 3) if small else '-'} |")
