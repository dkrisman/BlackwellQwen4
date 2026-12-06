### Checklist

- [x] I searched related issues but found no solution.
- [x] The bug persists in the latest version.
- [x] Issues without environment info and a minimal reproducible demo are hard to resolve and may receive no feedback.
- [x] If this is not a bug report but a general question, please start a discussion at https://github.com/sgl-project/sglang/discussions. Otherwise, it will be closed.
- [x] Please use English. Otherwise, it will be closed.

### Describe the bug

An `input_audio` or `audio_url` part sent to a multimodal model with no audio input returns HTTP 200, and the audio is never used. The prompt is the same as with no audio part at all, and the model answers as if nothing was attached. The client cannot tell that its audio was ignored.

On main (`lmsysorg/sglang:dev`, `0.0.0.dev1+gbba821131`) with `meta-models/Muse-Glimmer-30B`:

```
text only    HTTP 200 prompt_tokens=   75
input_audio  HTTP 200 prompt_tokens=   75
audio_url    HTTP 200 prompt_tokens=   75
image        HTTP 200 prompt_tokens=  174
```

Where it is lost:
- `protocol.py` turns `input_audio` into `audio_url`, and `jinja_template_utils.process_content_for_template_format` moves the URL into `audio_data`. It leaves a bare `{"type": "audio"}` part for the template.
- `serving_chat._validate_media_content` only rejects media when the model is not multimodal at all. It does not check modalities one by one.
- The processor then decides by itself. `MuseGlimmerMultimodalProcessor.process_mm_data_async` never passes `audio_data` to `load_mm_data`. Processors that do pass it can drop it in `legacy_load_mm_data`, which reads audio only `if multimodal_tokens.audio_token and audio_data`. Neither path raises.

Whether a user gets an error depends on the chat template. Qwen3.8's template raises on unknown part types, so `Qwen/Qwen3.8-27B-FP8` on the same image returns `400 "Unexpected item type in content."`. That is an error, but it doesn't say audio is unsupported. Templates that skip unknown parts give the silent 200 above. Qwen4 on the `qwen4` branch (#55182), which uses its own chat encoder, does the same: 200, prompt 41 -> 44 tokens, no audio features. Two processors already guard themselves: HYV4 VL (`hy_v4_vl.py:338-341`) and Muse Spark (`muse_spark_omni.py:1013`).

**Possible fix.** One generic check in `TokenizerManager`, after local multimodal processing: if the request has `audio_data` and the processor returned no audio item, reject it. That needs no per-model capability flag. It goes by what the processor actually produced.

```python
def _reject_unused_audio(request_obj, mm_inputs):
    """Reject audio that the model's processor did not turn into an audio item."""
    if not request_obj.audio_data or mm_inputs is None:
        return
    if not any(item.is_audio() for item in (mm_inputs.mm_items or [])):
        raise ValueError("This model does not accept audio input.")

# in _tokenize_one_request, right after the process_mm_data_async branches:
                _reject_unused_audio(obj, mm_inputs)
```

I tested it by mounting the patched `tokenizer_manager.py` into the same `:dev` image. The 400 comes back as `"type":"BadRequestError"`, the same as other request errors. The Gemma control ran with an earlier form of the check that raised an `HTTPException` instead and was otherwise identical.

| | Muse-Glimmer-30B (no audio) | gemma-4-E2B (audio model, control) |
|---|---|---|
| text only | 200, 75 tokens | 200, 28 tokens |
| `input_audio` | **400** `This model does not accept audio input.` | 200, 104 tokens (audio used) |
| `audio_url` | **400** (same) | 200, 104 tokens |
| image | 200, 174 tokens | 200, 285 tokens |

Open points:
- The `mm_inputs is None` skip keeps EPD language-only requests that wait on a remote encoder out of the check.
- Processors that represent audio as something other than an audio `MultimodalDataItem` would be rejected wrongly. I only checked Gemma 4 E2B. Qwen3-Omni, Whisper and the MiMo audio paths are worth a look.
- Video sent to image-only models probably has the same gap. I did not test it, because some processors turn video into image items and a plain modality check could misfire there.

Glad to open a PR with a unit test.

### Reproduction

Server (any GPU; I used an RTX PRO 6000 Blackwell):

```
python3 -m sglang.launch_server --model-path meta-models/Muse-Glimmer-30B --trust-remote-code --context-length 32768
```

Client: the script below (stdlib only). It generates a 3 s WAV and a small PNG, then sends the same question as text only, with `input_audio`, with `audio_url`, and with an image as a control.

<details>
<summary>sglang_audio_drop_repro.py</summary>

```python
#!/usr/bin/env python3
"""Repro: an audio part sent to a vision-language model without an audio encoder is dropped silently.

Server: python3 -m sglang.launch_server --model-path Qwen/Qwen3.8-27B-FP8 --context-length 32768
Client: python3 sglang_audio_drop_repro.py [http://127.0.0.1:30000]   (stdlib only)

Sends the same question four ways: text only, + input_audio (base64 WAV), + audio_url (WAV data URI), and + an image
(control). Expected on the bug: both audio requests return HTTP 200 with the same prompt_tokens as text only.
"""

import base64
import io
import json
import math
import struct
import sys
import urllib.error
import urllib.request
import wave
import zlib

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:30000").rstrip("/")
QUESTION = "Is there any audio attached to this message? If so, describe it in one sentence."


def wav_b64(seconds=3.0, rate=16000, freq=440.0):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", int(12000 * math.sin(2 * math.pi * freq * i / rate)))
                               for i in range(int(seconds * rate))))
    return base64.b64encode(buf.getvalue()).decode()


def png_b64(size=256):
    # solid red square, stdlib PNG encoder
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * size for _ in range(size))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return base64.b64encode(png).decode()


def model():
    with urllib.request.urlopen(BASE + "/v1/models", timeout=30) as r:
        return json.load(r)["data"][0]["id"]


def ask(label, extra_parts):
    content = extra_parts + [{"type": "text", "text": QUESTION}]
    body = {"model": MODEL, "temperature": 0, "max_tokens": 60,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            d = json.load(r)
        print(f"{label:12s} HTTP {r.status} prompt_tokens={d['usage']['prompt_tokens']:5d} "
              f"{d['choices'][0]['message']['content']!r}", flush=True)
    except urllib.error.HTTPError as e:
        print(f"{label:12s} HTTP {e.code} {e.read().decode()[:300]}", flush=True)


MODEL = model()
audio = wav_b64()
ask("text only", [])
ask("input_audio", [{"type": "input_audio", "input_audio": {"data": audio, "format": "wav"}}])
ask("audio_url", [{"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64," + audio}}])
ask("image", [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64()}}])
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
