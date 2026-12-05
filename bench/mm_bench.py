#!/usr/bin/env python3
"""Multimodal A/B bench (ours, 2026-12-05): per request TTFT, prompt tokens, peak GPU MiB of the frontend/tokenizer
process (tok_mib) and engine (sched_mib: SGLang scheduler / vLLM EngineCore) during the request, container CPU seconds (cgroup), answer. Videos run cold then repeated
(repeat = prefix-cache hit, so its TTFT ~ decode + preprocess + hash alone).
Usage: mm_bench.py BASE_URL MEDIA_DIR CONTAINER OUT_JSONL LABEL   (media: mm_media.py OUT --hd, plus bbb_30s.mp4)"""
import concurrent.futures as cf, glob, json, subprocess, sys, threading, time

BASE, D, CONT, OUT, LABEL = sys.argv[1:6]
sys.argv = sys.argv[:3]
here = __file__.rsplit("/", 1)[0] if "/" in __file__ else "."
exec(open(f"{here}/mm_test.py").read().split('show("small image"')[0])  # ask/img/vid/txt

cid = subprocess.run(["docker", "inspect", "-f", "{{.Id}}", CONT], capture_output=True, text=True).stdout.strip()
CPU_STAT = f"/sys/fs/cgroup/system.slice/docker-{cid}.scope/cpu.stat"


def cpu_s():
    for line in open(CPU_STAT):
        if line.startswith("usage_usec"):
            return int(line.split()[1]) / 1e6


class Peak:  # nvidia-smi sampler: peak MiB per process name while active
    def __init__(self):
        self.peak = {}; self.on = False
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while True:
            if self.on:
                out = subprocess.run(["nvidia-smi", "--query-compute-apps=process_name,used_memory",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
                for l in out.splitlines():
                    name, mib = [x.strip() for x in l.rsplit(",", 1)]
                    if "sglang" in name or "EngineCore" in name or name.endswith("python3") or "vllm" in name.lower():
                        key = "sched" if ("sglang" in name or "EngineCore" in name) else "tok"  # engine / frontend
                        self.peak[key] = max(self.peak.get(key, 0), int(mib))
            time.sleep(0.25)


P = Peak()


def safe_ask(*a):  # a dropped connection (engine crash) is a result, not a harness crash
    try:
        return ask(*a)
    except Exception as e:
        return None, f"ERR {e!r}"[:300], None


def alive():
    return subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", CONT], capture_output=True,
                          text=True).stdout.strip() == "true"


def run(name, jobs):
    """jobs: list of (content, max_tokens); run in parallel; one record per job."""
    P.peak = {}; P.on = True; c0 = cpu_s(); t0 = time.time()
    with cf.ThreadPoolExecutor(len(jobs)) as ex:
        res = list(ex.map(lambda j: safe_ask(*j), jobs))
    wall = time.time() - t0; P.on = False; time.sleep(0.3); c1 = cpu_s()
    for i, (ttft, ans, pt) in enumerate(res):
        rec = {"arm": LABEL, "test": name if len(res) == 1 else f"{name}#{i}", "ttft": ttft and round(ttft, 2),
               "wall": round(wall, 2), "prompt": pt, "cpu_s": round(c1 - c0, 1), "tok_mib": P.peak.get("tok"),
               "sched_mib": P.peak.get("sched"), "answer": ans[:200]}
        print(json.dumps(rec), flush=True); open(OUT, "a").write(json.dumps(rec) + "\n")
    if not alive():
        print("CONTAINER DIED", flush=True); open(OUT, "a").write(json.dumps({"arm": LABEL, "died_after": name}) + "\n")
        sys.exit(2)


V = lambda n, q: ([vid(n), txt(q)], 120)
run("img 512", [([img("small.png"), txt("What text is written and what is the background color?")], 60)])
run("img 4096", [([img("big.png"), txt("Read all text in the image, including any small text.")], 60)])
run("img 4096 x4 distinct", [([img(f"big{i}.png"), txt("Read the large text.")], 30) for i in range(4)])
for n, q in [("v120.mp4", "How many scenes? List the labels in order."),
             ("bbb_30s.mp4", "Describe what happens in this video in two sentences."),
             ("n300.mp4", "Describe this video in one sentence. What numbers or text appear?")]:
    run(f"{n} cold", [V(n, q)])
    run(f"{n} repeat", [V(n, q)])
run("n120 x4 distinct", [V(f"n120_{i}.mp4", "Describe this video in one sentence.") for i in range(4)])
DOCS = "\n\n".join(open(f, errors="ignore").read()
                   for f in sorted(glob.glob(__import__("os").environ.get("QWEN4_FILLER", "data/filler/**/*.txt"), recursive=True)))
t = DOCS
while len(t) < 3_100_000:
    t += "\n\n" + DOCS
t = f"[{LABEL}]\n" + t[:3_000_000]; mid = len(t) // 2
t = t[:mid] + "\n\nThe secret passphrase is MANGO-7714.\n\n" + t[mid:]
run("1M needle", [(t + "\n\nWhat is the secret passphrase? Answer only the passphrase.", 20)])
run("text", [("What is 17*23? Answer only the number.", 20)])
