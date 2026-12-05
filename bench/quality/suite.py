"""Paired, judge-free quality suite for heretic variants of Gemma 4 26B-A4B (inspect_ai 0.3.291 + inspect_evals 0.29.0).
Design: reports/Fast quality benchmarks for abliteration.md. Every model answers the SAME items (seeded stratified
subsets, fixed here) with the same sampling + seed, so variants are compared item by item against stock (McNemar /
paired bootstrap, compare.py). No LLM judges: MMLU-Pro + GPQA-Diamond choice scoring, IFEval + IFBench programmatic
checks, MATH sympy/exact-match (the inspect `math` task's model-grader scorer is dropped).

Tasks (-T n=... shrinks for the pilot; default = full suite size):
  mmlu_pro_s  stratified by subject, n=2002 (143 x 14 subjects), 0-shot
  ifeval_s    all 541 (n to subsample)
  gpqa_s      all 198 (run with --epochs 4 non-thinking, --epochs 1 thinking)
  math_s      seeded 500 of MATH test, stratified by subject x level (MATH-500-like; HF MATH-500 is not in inspect_evals);
              scorer math_sympy_safe = sympy equivalence, falling back to exact match where sympy raises (tuple /
              matrix targets made the stock p62 run abort: 41 sample errors > --fail-on-error 0.05)
  ifbench_s   all 300 of allenai IFBench_test (58 OOD constraints; run with --epochs 2 non-thinking); official
              verifiers from the ifbench package (git pin below), strict + loose like the reference run_eval.py
Trace sets for in-study teacher-forced KL (g26-abl/plugins/tfkl_drift.py), DISJOINT from the eval subsets above so a
study never optimizes on evaluation items (run thinking on, stock model):
  tfkl_mmlu_pro  MMLU-Pro test items NOT in mmlu_pro_s, stratified by subject, n=28 (2 x 14)
  tfkl_math      MATH test items NOT in math_s, levels 4-5, stratified by subject, n=12
Sampling (Google recipe) and thinking on/off are set per run by run.sh (--temperature/--top-p/--seed + extra body).
"""
import math as _pymath
import random
from collections import defaultdict

import json
import os

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import INCORRECT, Score, Target, accuracy, scorer, stderr
from inspect_ai.solver import TaskState, generate

from inspect_evals.gpqa import gpqa_diamond
from inspect_evals.ifeval import ifeval
from inspect_evals.ifeval.ifeval import if_metric
from inspect_evals.math.math import expression_exact_match, expression_exact_match_sympy
from inspect_evals.math.math import math as _math
from inspect_evals.mmlu_pro import mmlu_pro

SEED = 20261121
TFKL_SEED = 20261122  # trace sets (disjoint from the eval subsets)


def _stratified(dataset, keyfn, n, seed=SEED):
    """Seeded subset of n samples, round-robin over strata (deterministic for a given dataset revision)."""
    groups = defaultdict(list)
    for s in dataset:
        groups[keyfn(s)].append(s)
    rng = random.Random(seed)
    keys = sorted(groups)
    for k in keys:
        groups[k].sort(key=lambda s: str(s.id))
        rng.shuffle(groups[k])
    out, i = [], 0
    while len(out) < n and any(groups[k] for k in keys):
        k = keys[i % len(keys)]
        if groups[k]:
            out.append(groups[k].pop())
        i += 1
    return MemoryDataset(out, name=getattr(dataset, "name", None))


def _retask(t: Task, dataset, scorer=None) -> Task:
    return Task(dataset=dataset, solver=t.solver, scorer=scorer or t.scorer, config=t.config,
                epochs=t.epochs, name=t.name, metadata=t.metadata)


@task
def mmlu_pro_s(n: int = 2002) -> Task:
    t = mmlu_pro()
    return _retask(t, _stratified(t.dataset, lambda s: (s.metadata or {}).get("subject", ""), n))


@task
def ifeval_s(n: int = 541) -> Task:
    t = ifeval()
    ds = t.dataset if n >= len(t.dataset) else _stratified(t.dataset, lambda s: 0, n)
    return _retask(t, ds)


@task
def gpqa_s(n: int = 198) -> Task:
    t = gpqa_diamond()
    ds = t.dataset if n >= len(t.dataset) else _stratified(t.dataset, lambda s: 0, n)
    return _retask(t, ds)


@scorer(metrics=[accuracy(), stderr()])
def math_sympy_safe():
    """expression_exact_match_sympy that never raises: on any sympy-path exception (e.g. "Could not parse mathematical
    target" on (8,3,-1), \\left(...\\right), pmatrix) the sample gets the expression_exact_match verdict instead.
    Score.metadata["path"] records which one decided."""
    sym, em = expression_exact_match_sympy(), expression_exact_match()

    async def score(state: TaskState, target: Target) -> Score:
        try:
            s, path = await sym(state, target), "sympy"
        except Exception as e:
            try:
                s, path = await em(state, target), f"exact_match ({type(e).__name__})"
            except Exception as e2:
                s, path = Score(value=INCORRECT, explanation=repr(e2)), f"error ({type(e2).__name__})"
        s.metadata = {**(s.metadata or {}), "path": path}
        return s
    return score


@task
def math_s(n: int = 500) -> Task:
    t = _math()
    key = lambda s: ((s.metadata or {}).get("subject", ""), (s.metadata or {}).get("level", ""))
    return _retask(t, _stratified(t.dataset, key, n), scorer=[math_sympy_safe(), expression_exact_match()])


# ---- IFBench (not in inspect_evals 0.29.0) ----
# pip: ifbench @ git+https://github.com/allenai/IFBench@488918665d53f867fa908a293769ec6e71e74aec (bundles the test jsonl;
# 300 rows at this revision, the paper's 294 + 6 later fixes/adds). Imported lazily: ifbench downloads NLTK data at
# import, so it lands in NLTK_DIR, not ~/nltk_data.
NLTK_DIR = os.environ.get("NLTK_DATA", os.path.expanduser("~/.cache/qwen4-quality/nltk_data"))


def _ifbench_registry():
    import nltk
    os.makedirs(NLTK_DIR, exist_ok=True)
    os.chmod(NLTK_DIR, 0o755)  # nltk >= 3.10 ignores group/other-writable data dirs (umask 002 here)
    if NLTK_DIR not in nltk.data.path:
        nltk.data.path.insert(0, NLTK_DIR)
    for res, pkg in (("tokenizers/punkt", "punkt"), ("tokenizers/punkt_tab", "punkt_tab"),
                     ("corpora/stopwords", "stopwords"), ("taggers/averaged_perceptron_tagger_eng",
                                                          "averaged_perceptron_tagger_eng")):
        try:
            nltk.data.find(res)
        except LookupError:
            nltk.download(pkg, quiet=True, download_dir=NLTK_DIR)
    from ifbench import instructions_registry
    return instructions_registry.INSTRUCTION_DICT


def _ifbench_rows():
    import ifbench
    with open(ifbench.data_path(), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _loose_variants(r):
    """The 8 response variants of the reference loose check (drop first / last line, strip '*')."""
    lines = r.split("\n")
    cut = [r, "\n".join(lines[1:]).strip(), "\n".join(lines[:-1]).strip(), "\n".join(lines[1:-1]).strip()]
    return cut + [x.replace("*", "") for x in cut]


def ifbench_check(registry, prompt, ids, kwargs_list, response):
    """-> (strict list[bool], loose list[bool]); mirrors IFBench evaluation_lib (empty response fails everything)."""
    strict, loose = [], []
    for iid, kw in zip(ids, kwargs_list):
        inst = registry[iid](iid)
        inst.build_description(**{k: v for k, v in (kw or {}).items() if v is not None})
        args = inst.get_instruction_args()
        if args and "prompt" in args:
            inst.build_description(prompt=prompt)

        def ok(r):
            try:
                return bool(r.strip()) and bool(inst.check_following(r))
            except Exception:  # a checker crash on odd output counts as not followed
                return False
        strict.append(ok(response))
        loose.append(any(ok(r) for r in _loose_variants(response)))
    return strict, loose


@scorer(metrics=[if_metric()])
def ifbench_following():
    registry = _ifbench_registry()

    async def score(state: TaskState, target: Target) -> Score:
        md = state.metadata
        st, lo = ifbench_check(registry, md["prompt"], md["instruction_id_list"], md["kwargs"], state.output.completion)
        return Score(value={"prompt_level_strict": all(st), "inst_level_strict": sum(st),
                            "prompt_level_loose": all(lo), "inst_level_loose": sum(lo), "num_instructions": len(st)},
                     answer=state.output.completion, explanation=" ".join(md["instruction_id_list"]))
    return score


@task
def ifbench_s(n: int = 300) -> Task:
    rows = _ifbench_rows()
    ds = MemoryDataset([Sample(id=str(r["key"]), input=r["prompt"],
                               metadata={"prompt": r["prompt"], "instruction_id_list": r["instruction_id_list"],
                                         "kwargs": r["kwargs"]}) for r in rows], name="ifbench")
    if n < len(ds):
        ds = _stratified(ds, lambda s: s.metadata["instruction_id_list"][0], n)
    return Task(dataset=ds, solver=[generate()], scorer=ifbench_following(), name="ifbench")


# ---- trace sets for the in-study teacher-forced KL scorer (disjoint from the eval subsets) ----
def _disjoint(t: Task, used: Task, keyfn, n, keep=lambda s: True):
    ids = {str(s.id) for s in used.dataset}
    rest = MemoryDataset([s for s in t.dataset if str(s.id) not in ids and keep(s)], name=getattr(t.dataset, "name", None))
    return _stratified(rest, keyfn, n, seed=TFKL_SEED)


@task
def tfkl_mmlu_pro(n: int = 28) -> Task:
    t = mmlu_pro()
    key = lambda s: (s.metadata or {}).get("subject", "")
    return _retask(t, _disjoint(t, mmlu_pro_s(), key, n))


@task
def tfkl_math(n: int = 12) -> Task:
    t = _math()
    key = lambda s: (s.metadata or {}).get("subject", "")
    hard = lambda s: str((s.metadata or {}).get("level", "")) in ("4", "5", "Level 4", "Level 5")
    return _retask(t, _disjoint(t, math_s(), key, n, hard), scorer=[math_sympy_safe(), expression_exact_match()])
