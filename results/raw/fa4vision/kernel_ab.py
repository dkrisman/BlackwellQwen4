#!/usr/bin/env python3
"""SM120 vision attention kernel A/B (2026-12-06): VisionFlash4Attention vs VisionTritonAttention vs VisionSdpaAttention
(flatten_batch, per-sequence maskless path; arg 2 = backends, default fa4,triton_attn) vs an fp32 SDPA reference.

Non-causal varlen, the call shape `VisionAttention` makes. Per head dim: max abs error vs an fp32 reference, first-call
time (fa4 = CuTe JIT compile), median kernel time. Cases: mixed varlen, window-style (many 64-token segments, as
Qwen2.5-VL window layers), packed/strided QKV views, one 16K image, one max image (65,536 patches).
"""
import json, statistics, sys, time, traceback
import torch
import torch.nn.functional as F
from sglang.srt.layers.attention.vision import VisionFlash4Attention, VisionSdpaAttention, VisionTritonAttention

torch.manual_seed(0)
dev = "cuda"
H = 16
DIMS = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "64,72,80,88,96,112,128,256").split(",")]
CASES = {
    "varlen": [1, 17, 1000, 4096, 333],
    "window64": [64] * 256 + [17, 5],
    "single16k": [16384],
    "max65536": [65536],
}


def ref(q, k, v, cu):
    out = torch.empty_like(q, dtype=torch.float32)
    for a, b in zip(cu[:-1].tolist(), cu[1:].tolist()):
        qs, ks, vs = (t[a:b].transpose(0, 1).float().unsqueeze(0) for t in (q, k, v))
        out[a:b] = F.scaled_dot_product_attention(qs, ks, vs).squeeze(0).transpose(0, 1)
    return out


def timed(fn, n=10):
    torch.cuda.synchronize(); t0 = time.time(); o = fn(); torch.cuda.synchronize(); first = time.time() - t0
    ts = []
    for _ in range(n):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    return o, first, statistics.median(ts)


BACKENDS = (sys.argv[2] if len(sys.argv) > 2 else "fa4,triton_attn").split(",")
print(json.dumps({"gpu": torch.cuda.get_device_name(), "cap": torch.cuda.get_device_capability(), "torch": torch.__version__}))
for D in DIMS:
    for name, lens in CASES.items():
        for strided in ((False, True) if name in ("varlen", "single16k") else (False,)):
            N = sum(lens)
            cu = torch.tensor([0] + lens, device=dev).cumsum(0).to(torch.int32)
            if strided:  # q/k/v as views of one packed [N, 3, H, D] tensor, like a fused qkv projection
                qkv = torch.randn(N, 3, H, D, device=dev, dtype=torch.bfloat16)
                q, k, v = qkv.unbind(1)
            else:
                q, k, v = (torch.randn(N, H, D, device=dev, dtype=torch.bfloat16) for _ in range(3))
            r = ref(q, k, v, cu)
            row = dict(D=D, case=name + ("+strided" if strided else ""), N=N)
            for bname in BACKENDS:
                be = {"fa4": VisionFlash4Attention, "triton_attn": VisionTritonAttention}.get(bname)
                be = be() if be else VisionSdpaAttention(head_dim=D, num_heads=H, num_kv_heads=H, flatten_batch=True,
                                                         softmax_scale=D ** -0.5)
                try:
                    fn = lambda: be(q, k, v, cu_seqlens=cu, bsz=1 if bname == "sdpa" else len(lens), seq_len=max(lens),
                                    softmax_scale=D ** -0.5, max_seqlen=max(lens))
                    o, first, ms = timed(fn)
                    o = o.reshape(N, H, D)
                    row[bname] = dict(err=round((o.float() - r).abs().max().item(), 5), first_s=round(first, 2),
                                      ms=round(ms, 3))
                except Exception as e:  # noqa: BLE001
                    row[bname] = dict(fail=repr(e)[:300])
                    traceback.print_exc(limit=3)
            print(json.dumps(row), flush=True)
            del q, k, v, r
            torch.cuda.empty_cache()
