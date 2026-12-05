#!/usr/bin/env python3
"""Paired comparison of quality-suite runs (inspect_ai JSON logs) against a base run.

Per item: correct (MMLU-Pro / GPQA choice == C, MATH math_sympy_safe (or old sympy) == C, IFEval prompt-level strict, IFBench prompt-level loose
= the IFBench paper's headline), truncated (stop_reason max_tokens), empty answer, output tokens, reasoning chars (thinking runs). GPQA epochs are averaged per question
before pairing (clustered by question id).

Per benchmark and variant vs base: accuracy, paired delta with a paired bootstrap 95% CI (resampling question ids),
exact McNemar on (base-only, variant-only) items, answer-change rate. Macro: mean of per-benchmark deltas with a
stratified paired bootstrap CI, Holm-corrected one-sided p for "variant worse" across variants, and the
non-inferiority call (CI lower bound > -MARGIN points). Health: truncated / empty rates and median / p90 tokens.

--null DIR: a stock rerun (same seed, same server build) scored against BASE as the nondeterminism / flip-rate floor.
Adds "null changed %" and "null discordant %" columns to the per-benchmark table (a variant's answer-change and
base-only + variant-only rates are read against these), a null-vs-base section (its CI should straddle 0) and a health
row. The null never enters the macro / Holm table. Without --null the output is unchanged.

Usage: compare.py BASE_DIR NAME=DIR [NAME=DIR ...] [--null DIR] [--margin 1.5] [--boot 5000]
"""
import argparse, glob, json, random, statistics
from collections import defaultdict
from math import comb

ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("variants", nargs="+")
ap.add_argument("--null", help="stock rerun log dir (same seed) for the flip-rate floor")
ap.add_argument("--margin", type=float, default=1.5)
ap.add_argument("--boot", type=int, default=5000)
a = ap.parse_args()


def bench_of(task):
    t = task.split("@")[-1].split("/")[-1]
    for k in ("mmlu_pro", "ifbench", "ifeval", "gpqa", "math"):
        if k.replace("_", "") in t.replace("_", "").replace("-", ""):
            return k
    return t


def correct(bench, scores):
    if bench in ("ifeval", "ifbench"):
        key, lvl = ("instruction_following", "prompt_level_strict") if bench == "ifeval" else \
            ("ifbench_following", "prompt_level_loose")
        v = scores.get(key, {}).get("value", {})
        return bool(v.get(lvl)) if isinstance(v, dict) else None
    if bench == "math":  # math_sympy_safe (never raises); old logs: expression_exact_match_sympy
        key = "math_sympy_safe" if "math_sympy_safe" in scores else "expression_exact_match_sympy"
    else:
        key = "choice"
    v = scores.get(key, {}).get("value")
    return None if v is None else v == "C"


def answer_text(msg):
    c = msg.get("content")
    if isinstance(c, str):
        return c, 0
    c = c or []
    text = "".join(x.get("text", "") for x in c if x.get("type") == "text")
    reason = sum(len(x.get("reasoning", "") or "") for x in c if x.get("type") == "reasoning")
    return text, reason


def load(d):
    """-> {bench: {qid: {"c": mean correct over epochs, "items": [...]}}}"""
    out = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(f"{d}/*.json"):
        log = json.load(open(f))
        if log.get("status") != "success":
            print(f"warning: {f} status {log.get('status')}")
        bench = bench_of(log["eval"]["task"])
        errs = [s for s in log.get("samples", []) if s.get("error")]
        if errs:  # errored / cancelled samples (e.g. a scorer exception) are dropped, not counted as empty answers
            print(f"warning: {f} skips {len(errs)} errored samples")
        for s in log.get("samples", []):
            if s.get("error"):
                continue
            ch = s["output"]["choices"][0] if s["output"].get("choices") else {}
            text, rchars = answer_text(ch.get("message", {}) or {})
            out[bench][str(s["id"])].append({
                "c": correct(bench, s.get("scores", {})), "trunc": ch.get("stop_reason") == "max_tokens",
                "empty": not text.strip(), "tok": (s["output"].get("usage") or {}).get("output_tokens", 0),
                "rchars": rchars, "ans": text.strip()[-200:]})
    return out


def mcnemar(n1, n2):
    n = n1 + n2
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(n1, n2) + 1)) / 2 ** n)


def qmean(items):
    v = [x["c"] for x in items if x["c"] is not None]
    return sum(v) / len(v) if v else None


def pair(R, bench):
    """-> (row tuple, per-question diffs) for run R vs base on one benchmark, or None."""
    qs = [q for q in base[bench] if q in R.get(bench, {})]
    pb = {q: qmean(base[bench][q]) for q in qs}
    pv = {q: qmean(R[bench][q]) for q in qs}
    qs = [q for q in qs if pb[q] is not None and pv[q] is not None]
    if not qs:
        return None
    accb = sum(pb[q] for q in qs) / len(qs); accv = sum(pv[q] for q in qs) / len(qs)
    n1 = n2 = changed = 0
    for q in qs:  # McNemar on epoch-1 items; answer-change on epoch-1 answers
        ib, iv = base[bench][q][0], R[bench][q][0]
        if ib["c"] is None or iv["c"] is None:
            continue
        n1 += ib["c"] and not iv["c"]; n2 += iv["c"] and not ib["c"]
        changed += ib["ans"] != iv["ans"]
    diffs = [pv[q] - pb[q] for q in qs]
    boots = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(a.boot))
    lo, hi = boots[int(0.025 * a.boot)], boots[int(0.975 * a.boot)]
    return (len(qs), 100 * accb, 100 * accv, 100 * (accv - accb), 100 * lo, 100 * hi, n1, n2,
            mcnemar(n1, n2), 100 * changed / len(qs)), diffs


base = load(a.base)
rng = random.Random(0)
rows, macro = [], {}
health = []
specs = [f"base={a.base}"] + a.variants + ([f"null={a.null}"] if a.null else [])
nullrow = {}
for spec in specs:
    name, d = spec.split("=", 1)
    R = base if name == "base" else load(d)
    allit = [x for b in R.values() for q in b.values() for x in q]
    toks = sorted(x["tok"] for x in allit) or [0]
    health.append((name, len(allit), 100 * sum(x["trunc"] for x in allit) / max(1, len(allit)),
                   100 * sum(x["empty"] for x in allit) / max(1, len(allit)), statistics.median(toks),
                   toks[int(0.9 * (len(toks) - 1))], statistics.median([x["rchars"] for x in allit] or [0])))
    if name == "base":
        continue
    deltas = {}
    for bench in sorted(base):
        res = pair(R, bench)
        if res is None:
            continue
        if a.null and spec == specs[-1]:
            nullrow[bench] = res[0]
            continue
        deltas[bench] = res[1]
        rows.append((name, bench) + res[0])
    if deltas:
        point = sum(sum(v) / len(v) for v in deltas.values()) / len(deltas)
        boots = sorted(sum(sum(rng.choice(v) for _ in v) / len(v) for v in deltas.values()) / len(deltas)
                       for _ in range(a.boot))
        p_worse = sum(b >= 0 for b in boots) / a.boot  # one-sided bootstrap p for "variant worse than base"
        macro[name] = (100 * point, 100 * boots[int(0.025 * a.boot)], 100 * boots[int(0.975 * a.boot)], p_worse)

# Holm step-down across variants on the one-sided "variant worse than base" p-values
order = sorted(macro, key=lambda n: macro[n][3])
holm, m, running = {}, len(order), 0.0
for i, n in enumerate(order):
    running = max(running, min(1.0, (m - i) * macro[n][3]))
    holm[n] = running

print("## Per benchmark (paired vs base; delta in points, CI = paired bootstrap over questions)\n")
def row_md(r):
    return f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.1f} | {r[4]:.1f} | {r[5]:+.1f} | [{r[6]:+.1f}, {r[7]:+.1f}] | {r[8]}:{r[9]} | {r[10]:.3g} | {r[11]:.0f} |"


def null_cols(bench):
    nr = nullrow.get(bench)
    return " n/a | n/a |" if nr is None else f" {nr[9]:.0f} | {100 * (nr[6] + nr[7]) / nr[0]:.1f} |"


hdr = "| variant | benchmark | n | base % | variant % | delta | 95% CI | base-only : variant-only | McNemar p | answers changed % |"
print(hdr + (" null changed % | null discordant % |" if a.null else ""))
print("|---" * (10 + 2 * bool(a.null)) + "|")
for r in rows:
    print(row_md(r) + (null_cols(r[1]) if a.null else ""))
if a.null:
    print(f"\n## Null: stock rerun vs base ({a.null}; same seed = nondeterminism floor, delta CI should straddle 0)\n")
    print(hdr)
    print("|---" * 10 + "|")
    for bench, nr in sorted(nullrow.items()):
        print(row_md(("null", bench) + nr))
print(f"\n## Macro (mean of per-benchmark deltas; non-inferior if CI lower bound > -{a.margin})\n")
print("| variant | macro delta | 95% CI | Holm-adjusted p (variant worse) | non-inferior |")
print("|---|---|---|---|---|")
for n, (pt, lo, hi, pw) in macro.items():
    print(f"| {n} | {pt:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {holm[n]:.3g} | {'yes' if lo > -a.margin else 'NO'} |")
print("\n## Health (all items)\n")
print("| run | items | truncated % | empty answer % | median out tokens | p90 out tokens | median reasoning chars |")
print("|---|---|---|---|---|---|---|")
for h in health:
    print(f"| {h[0]} | {h[1]} | {h[2]:.1f} | {h[3]:.1f} | {h[4]:.0f} | {h[5]:.0f} | {h[6]:.0f} |")
