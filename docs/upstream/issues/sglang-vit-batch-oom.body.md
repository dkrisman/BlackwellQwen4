### Checklist

- [x] I searched related issues but found no solution.
- [x] The bug persists in the latest version.
- [x] Issues without environment info and a minimal reproducible demo are hard to resolve and may receive no feedback.
- [x] If this is not a bug report but a general question, please start a discussion at https://github.com/sgl-project/sglang/discussions. Otherwise, it will be closed.
- [x] Please use English. Otherwise, it will be closed.

### Describe the bug

`_batch_encode_per_image_misses` (`managers/mm_schedule.py`, from #24013) sends every uncached image of a prefill
step to the model in one call. For the Qwen3-VL family, `Qwen3VLForConditionalGeneration._get_visual_feature`
(`models/qwen3_vl.py`) then runs a single `self.visual(...)` over all of them, so ViT activation memory scales with
the total patch count of the step. When the memory left after the static pool and a long prefill fits one large image
but not two, a burst of concurrent image requests triggers a CUDA OOM in the scheduler. Every in-flight request gets
HTTP 500 and the server exits.

The same images sent one at a time work. The failing call held 2 images of 65,536 pre-merge patches each (4096x4096
at patch 16). I logged the item count of every `_get_visual_feature` call: before the crash there were only 1-image
calls, then a 2-image call, then the OOM. With `chunked_prefill_size=8192` / `max_prefill_tokens=16384`, a step
reaches two of these 16K-token images, so 4 concurrent requests are enough.

It needs tight headroom. With the default `--mem-fraction-static`, `available_gpu_mem` was 16.1 GB and nothing
failed; with `--mem-fraction-static 0.91` it was 5.2 GB and the burst failed every time. Qwen3.5 / Qwen3.8 models (and Qwen4
on the `qwen4` branch) subclass `Qwen3VLForConditionalGeneration` and go through this path. I first hit it on Qwen4-35B-A3B with DFlash at 1M context and
`mem_fraction_static=0.91` (4.9 GB headroom), and reduced it to the case below, which has no speculative decoding.

Reproduced on:
- main: `lmsysorg/sglang:dev`, sglang `0.0.0.dev1+gbba821131`. Main HEAD as of 2026-12-06 has no changes to
  `mm_schedule.py` or `qwen3_vl.py` since then.
- release 1.0.0: `lmsysorg/sglang:latest`, same failure, same 1.05 GiB allocation.

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.05 GiB. GPU 0 has a total capacity of 94.96 GiB of
which 1.06 GiB is free. Process 1 has 660.00 MiB memory in use. Including non-PyTorch memory, this process has
91.72 GiB memory in use. Of the allocated memory 89.51 GiB is allocated by PyTorch, with 1.50 GiB allocated in
private pools (e.g., CUDA Graphs), and 601.86 MiB is reserved by PyTorch but unallocated.
```

Traceback, sglang frames (dev image):

```
managers/scheduler.py:5971 run_batch
managers/tp_worker.py:738 forward_batch_generation
model_executor/model_runner.py:2352 _forward_raw
model_executor/runner/prefill_cuda_graph_runner.py:2761 execute
model_executor/runner/prefill_cuda_graph_runner.py:2618 _execute_body_capture
models/qwen3_vl.py:1638 forward
managers/mm_utils.py:824 general_mm_embed_routine
managers/mm_utils.py:716 prepare_mm_inputs
managers/mm_utils.py:461 embed_mm_inputs
managers/mm_schedule.py:817 get_embedding_and_mask
managers/mm_schedule.py:674 _get_chunked_prefill_embedding
managers/mm_schedule.py:461 _batch_encode_per_image_misses
models/qwen3_vl.py:1431 get_image_feature
models/qwen3_vl.py:1456 _get_visual_feature
models/qwen3_vl.py:988 forward
models/qwen3_vl.py:280 forward
models/qwen3_vl.py:173 forward
```

**Possible fix.** In `_get_visual_feature`, encode the items in groups of at most N pre-merge patches and
concatenate the outputs. ViT output rows are per item and in order, so this is exact. An item above N runs alone.
I have this as a small patch:
- `SGLANG_VIT_MAX_PATCHES = EnvInt(65536)` in `environ.py`, which is one image at 16,384 vision tokens; 0 restores
  the single call.
- 3 cases in `test_qwen3_vl_feature_materialization.py` (CPU).

With the patch, the repro below passes: all requests are answered and the server stays up. Greedy outputs with
logprobs matched the single call within boot-to-boot noise: 16/16 identical token sequences, max |Δlogprob| 0.0165
vs 0.0122 between two unpatched boots. Repeat-round latency was unchanged. Glad to open a PR if this direction works
for you. Open points:
- per-model in `qwen3_vl.py` vs generic in `_batch_encode_per_image_misses`;
- a fixed patch budget vs one derived from free memory;
- the patch skips the `use_data_parallel` path.

Unverified side note: before the crash, the same 16K-token image was encoded about every 10 s, once per 8K prefill
chunk, which looks related to #44129.

### Reproduction

Server (RTX PRO 6000 Blackwell 96 GB; also reproduced with the 1.0.0 image):

```
python3 -m sglang.launch_server --model-path Qwen/Qwen3.8-27B-FP8 --trust-remote-code \
  --context-length 262144 --mem-fraction-static 0.91
```

Client: the script below (stdlib + Pillow). It sends one ~214K-token text request, then one 4096x4096 image alone,
then four distinct 4096x4096 images at once, then repeats the image steps. Output on the dev image:

```
long text:   72.7s prompt=213983 '9000'
round 1 single:   29.3s prompt=16403 'ZEBRA 42'
round 1 parallel 0:   26.2s ERROR <HTTPError 500: 'Internal Server Error'>
round 1 parallel 1:   26.2s ERROR <HTTPError 500: 'Internal Server Error'>
round 1 parallel 2:   26.2s ERROR <HTTPError 500: 'Internal Server Error'>
round 1 parallel 3:   26.2s ERROR <HTTPError 500: 'Internal Server Error'>
round 2 single:    0.0s ERROR ConnectionResetError(104, 'Connection reset by peer')
...
server not responding: ConnectionResetError(104, 'Connection reset by peer')
```

<details>
<summary>sglang_vit_oom_repro.py</summary>

```python
#!/usr/bin/env python3
"""Repro: concurrent large images OOM the scheduler in one batched ViT forward.

Server: python3 -m sglang.launch_server --model-path Qwen/Qwen3.8-27B-FP8 \
            --context-length 262144 --mem-fraction-static 0.91
Client: python3 sglang_vit_oom_repro.py [http://127.0.0.1:30000]   (needs Pillow)

1. one ~200K-token text request, 2. one 4096x4096 image alone, 3. four distinct 4096x4096 images at once,
4. steps 2-3 again. Expected on the bug: the 4 parallel requests return HTTP 500 and the server exits.
"""

import base64
import io
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw, ImageFont

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:30000").rstrip("/")
WORDS = ["ZEBRA 42", "APPLE 11", "RIVER 12", "TIGER 13", "CLOUD 14"]
COLORS = [(255, 255, 255), (250, 240, 200), (200, 230, 250), (230, 250, 210), (250, 215, 230)]


def model():
    with urllib.request.urlopen(BASE + "/v1/models", timeout=30) as r:
        return json.load(r)["data"][0]["id"]


def image(i):
    # 4096x4096 = 256x256 patches of 16 px = 65,536 pre-merge patches, ~16.4K prompt tokens
    im = Image.new("RGB", (4096, 4096), COLORS[i])
    ImageDraw.Draw(im).text((2048, 2048), WORDS[i], fill=(20, 20, 20), anchor="mm",
                            font=ImageFont.load_default(size=400))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def ask(content, max_tokens=30):
    body = {"model": MODEL, "temperature": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            d = json.load(r)
        return f"{time.time() - t0:6.1f}s prompt={d['usage']['prompt_tokens']} {d['choices'][0]['message']['content']!r}"
    except Exception as e:
        return f"{time.time() - t0:6.1f}s ERROR {e!r}"


def ask_image(url):
    return ask([{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "Read the large text."}])


MODEL = model()
long_text = "\n".join(f"Record {i}: the quick brown fox jumps over the lazy dog near river bank {i % 97}."
                      for i in range(9000))
print("long text:", ask(long_text + "\n\nHow many records are there? Answer with a number.", 8), flush=True)
images = [image(i) for i in range(5)]
for rnd in (1, 2):
    print(f"round {rnd} single:", ask_image(images[0]), flush=True)
    with ThreadPoolExecutor(4) as ex:
        for i, r in enumerate(ex.map(ask_image, images[1:])):
            print(f"round {rnd} parallel {i}:", r, flush=True)
try:
    urllib.request.urlopen(BASE + "/health", timeout=10)
    print("server alive")
except Exception as e:
    print(f"server not responding: {e!r}")
```

</details>

### Environment

```
Python: 3.12.16 (main, Dec  1 2026, 15:53:36) [Clang 23.1.3 ]
CUDA available: True
GPU 0: NVIDIA RTX PRO 6000 Blackwell Workstation Edition
GPU 0 Compute Capability: 12.0
CUDA_HOME: /usr/local/cuda
NVCC: Cuda compilation tools, release 13.0, V13.0.88
CUDA Driver Version: 580.196.11
PyTorch: 2.14.1+cu130
sglang: 0.0.0.dev1+gbba821131
sglang-kernel: 0.4.11
flashinfer_python: 0.7.5.post1
flashinfer_cubin: 0.7.5.post1
flashinfer_jit_cache: 0.7.5.post1+cu130
triton: 3.8.0
transformers: 5.19.0
torchao: Module Not Found
numpy: 2.3.5
aiohttp: 3.14.5
fastapi: 0.165.1
huggingface_hub: 1.33.0
interegular: 0.3.3
modelscope: 1.40.3
orjson: 3.13.0
outlines: 0.1.11
packaging: 26.4
psutil: 7.2.2
pydantic: 2.13.5
python-multipart: 0.0.34
pyzmq: 27.3.0
uvicorn: 0.55.0
uvloop: 0.23.0
vllm: Module Not Found
xgrammar: 0.2.9
openai: 2.8.0
tiktoken: 0.14.0
anthropic: 2.17.0
litellm: Module Not Found
torchcodec: 0.17.0+cu130
NVIDIA Topology: 
	GPU0	CPU Affinity	NUMA Affinity	GPU NUMA ID
GPU0	 X 	0-31	0		N/A

Legend:

  X    = Self
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
  NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
  PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
  PIX  = Connection traversing at most a single PCIe bridge
  NV#  = Connection traversing a bonded set of # NVLinks

ulimit soft: 1024
```
