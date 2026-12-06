### Checklist

- [x] I searched related issues but found no solution.
- [x] The bug persists in the latest version.
- [x] Issues without environment info and a minimal reproducible demo are hard to resolve and may receive no feedback.
- [x] If this is not a bug report but a general question, please start a discussion at https://github.com/sgl-project/sglang/discussions. Otherwise, it will be closed.
- [x] Please use English. Otherwise, it will be closed.

### Describe the bug

This is on the `qwen4` branch (#55182, `lmsysorg/sglang:qwen4`); main has no FP4 KV for QSA.

With `--kv-cache-dtype nvfp4`, Qwen4-35B-A3B allocates the generic NVFP4 pool and then crashes during decode CUDA graph capture. The error is a Triton dtype error, not an argument error:

```
File "layers/attention/qwen_sparse_attn_backend.py", line 2161, in _forward_trtllm_sparse
    qwen_sparse_kv_extraction_compact_triton(
File "layers/attention/qsa/sparse_attn.py", line 833, in qwen_sparse_kv_extraction_compact_triton
    _compact_kv[(batch, heads, triton.cdiv(num_cols, block_topk))](
...
File ".../triton/_utils.py", line 120, in canonicalize_dtype
    return type_canonicalisation_dict[dtype_str]
KeyError: 'float4_e2m1fn_x2'
```

QSA's FP4 format is `fp4_e4m3_block16`, which is already the default on Blackwell. Nothing rejects `nvfp4` for a QSA model, though:
- `handle_kv4_compatibility` (`arg_groups/kv_cache_hook.py:216-227`) checks `fp4_e4m3_block16` against `is_qwen_qsa`. `nvfp4` and `fp4_mx_block16` skip that and get only the generic backend checks.
- The Qwen4 override (`arg_groups/model_overrides/qwen4_exp.py`) handles only `auto` -> `fp4_e4m3_block16` and the draft-dtype rule.
- `QwenSparseAttnBackend._fp4_kv` returns `None` unless the pool's quant method is `FP4E4M3Block16KVCacheMethod`. The pool's `float4_e2m1fn_x2` K/V view then reaches `_compact_kv`, and Triton has no pointer type for it.

So a user who picks the documented generic FP4 KV dtype gets a crash at startup. The log says nothing about using `fp4_e4m3_block16` instead.

Same command with other dtypes, all with no speculative decoding:

| `--kv-cache-dtype` | result |
|---|---|
| `nvfp4` | KV pool allocated (`torch.float4_e2m1fn_x2`, 2,799,808 tokens), then the `KeyError` above in decode graph capture; server exits after ~2 min |
| `fp4_mx_block16` | fails at argument resolution: `AssertionError: KV4 MHA expects attention_backend to be one of ['triton', 'torch_native', 'flex_attention', 'trtllm_mha'], but got flashinfer`, which points at the attention backend rather than the dtype |
| `fp4_e4m3_block16` | boots in ~100 s (pool 3,248,192 tokens); 760- and 25,722-token requests answered; server stays up |

With DFlash (`--speculative-algorithm DFLASH`), `nvfp4` fails the same way, in the verify graph capture (`forward_extend` -> `_forward_trtllm_sparse`).

**Possible fix.** Reject the generic FP4 dtypes for QSA models in `handle_kv4_compatibility`, right after the existing `fp4_e4m3_block16` block:

```python
    if cfg.kv_cache_dtype not in ("nvfp4", "fp4_mx_block16"):
        return

    from sglang.srt.layers.attention.qsa.config import is_qwen_qsa

    if is_qwen_qsa(model_config_of(server_args).hf_config):
        raise ValueError(
            f"--kv-cache-dtype={cfg.kv_cache_dtype} is not supported by the QSA "
            "backend (Qwen4-Exp). Use --kv-cache-dtype=fp4_e4m3_block16 for FP4 KV."
        )
```

I checked this on `lmsysorg/sglang:qwen4` with the patched file mounted: both `nvfp4` and `fp4_mx_block16` now stop at argument resolution with `ValueError: --kv-cache-dtype=nvfp4 is not supported by the QSA backend (Qwen4-Exp). Use --kv-cache-dtype=fp4_e4m3_block16 for FP4 KV.` (and the same for `fp4_mx_block16`). Glad to open a PR against `qwen4` with a unit test, if you'd rather have that than fold it into #55182.

Related, but not the same: #54780 (FP8 K + FP4 V as a recipe), #55385 (FP4 `get_v_head_dim` OOM), #55481 (HiCache for FP4 KV), #55622 (FP8 pool passed as bytes before SM89, same kernel).

### Reproduction

`lmsysorg/sglang:qwen4`, one RTX PRO 6000 Blackwell 96 GB (SM120):

```
python3 -m sglang.launch_server --model-path Qwen/Qwen4-35B-A3B-FP8 --trust-remote-code \
  --context-length 262144 --kv-cache-dtype nvfp4
```

No request is needed. The server dies during startup, after `Capture target decode CUDA graph begin`.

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
sglang: 0.5.24.dev1+gcd1dc28
sglang-kernel: 0.4.11
flashinfer_python: 0.7.4
flashinfer_cubin: 0.7.4
flashinfer_jit_cache: 0.7.4+cu130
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
xgrammar: 0.2.7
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
