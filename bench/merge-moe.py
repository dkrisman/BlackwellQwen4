#!/usr/bin/env python3
"""Join moe-tune.sh group outputs (out/g*/E=*.json) into SGLang's config dir (2026-12-04)."""
import glob, json, os
T = __import__("os").environ.get("QWEN4_ROOT", "data") + "/moe-tune"
files = sorted(glob.glob(f"{T}/out/g*/E=*.json"))
names = {os.path.basename(f) for f in files}
assert len(names) == 1, names
merged = {}
for f in files:
    merged.update(json.load(open(f)))
merged = dict(sorted(merged.items(), key=lambda kv: int(kv[0])))
dst = f"{T}/sglang/configs/triton_3_8_0/{names.pop()}"
json.dump(merged, open(dst + ".tmp", "w"), indent=4); os.replace(dst + ".tmp", dst)
print(f"{len(merged)} batch sizes -> {dst}")
