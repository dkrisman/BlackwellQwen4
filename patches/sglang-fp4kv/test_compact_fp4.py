"""Unit test (ours, 2026-12-04): patched qwen_sparse_kv_extraction_compact_triton with an FP4 (float4_e2m1fn_x2) pool
vs sglang's torch reference dequantize_compressed_kv_fp4. Compact and strided (zero-fill) layouts."""
import torch
from sglang.srt.layers.attention.qsa.sparse_attn import qwen_sparse_kv_extraction_compact_triton as compact
from sglang.kernels.ops.quantization.fp4_compressed_kv import dequantize_compressed_kv_fp4 as deq

torch.manual_seed(0)
dev = "cuda"
SLOTS, HEADS, DIM, BATCH, TOPK, MAXLEN = 4096, 2, 256, 3, 64, 1024
codes_k = torch.randint(0, 256, (SLOTS, HEADS, DIM // 2), dtype=torch.uint8, device=dev)
codes_v = torch.randint(0, 256, (SLOTS, HEADS, DIM // 2), dtype=torch.uint8, device=dev)
# block scales: finite positive e4m3 values
sk = (torch.rand(SLOTS, HEADS, DIM // 16, device=dev) * 2 + 0.1).to(torch.float8_e4m3fn).view(torch.uint8)
sv = (torch.rand(SLOTS, HEADS, DIM // 16, device=dev) * 2 + 0.1).to(torch.float8_e4m3fn).view(torch.uint8)
k_pool = codes_k.view(torch.float4_e2m1fn_x2)  # what the pool hands over
v_pool = codes_v.view(torch.float4_e2m1fn_x2)
req_to_token = torch.randperm(SLOTS, device=dev, dtype=torch.int32)[: BATCH * MAXLEN].view(BATCH, MAXLEN).contiguous()
req_indices = torch.arange(BATCH, device=dev, dtype=torch.int32)
seq_lens = torch.tensor([900, 700, 1000], device=dev, dtype=torch.int32)
counts = torch.tensor([64, 40, 17], device=dev, dtype=torch.int32)
indices = torch.full((BATCH, TOPK), -1, device=dev, dtype=torch.int32)
for b in range(BATCH):
    indices[b, : counts[b]] = torch.randperm(int(seq_lens[b]), device=dev)[: counts[b]].sort().values.int()

def reference(stride=None):
    rows = int(counts.sum()) if stride is None else BATCH * stride
    rk = torch.zeros(rows, HEADS, DIM, dtype=torch.bfloat16, device=dev); rv = torch.zeros_like(rk)
    start = 0
    for b in range(BATCH):
        n = int(counts[b]); slots = req_to_token[b, indices[b, :n].long()].long()
        dk = deq(codes_k[slots], sk[slots], torch.float32).to(torch.bfloat16)
        dv = deq(codes_v[slots], sv[slots], torch.float32).to(torch.bfloat16)
        rk[start:start + n] = dk; rv[start:start + n] = dv
        start += n if stride is None else stride
    return rk, rv

ok = True
for stride in (None, 64):
    if stride is None:
        cu = torch.zeros(BATCH + 1, device=dev, dtype=torch.int32); cu[1:] = counts.cumsum(0)
        rows, zf = int(counts.sum()), 0
    else:
        cu = torch.zeros(BATCH + 1, device=dev, dtype=torch.int32)
        cu[1:] = torch.arange(1, BATCH + 1, device=dev, dtype=torch.int32) * stride
        rows, zf = BATCH * stride, stride
    ok_ = torch.empty(rows, HEADS, DIM, dtype=torch.bfloat16, device=dev).fill_(float("nan")); ov = ok_.clone()
    # strided layout: the kernel's valid_count is cu[b+1]-cu[b] = stride, so it relies on indices -1 / seq_len masks
    compact(k_pool, v_pool, req_to_token, req_indices, indices, seq_lens, cu, ok_, ov, BATCH, TOPK,
            zero_fill_cols=zf, k_scales=sk, v_scales=sv)
    torch.cuda.synchronize()
    rk, rv = reference(stride)
    good = torch.equal(ok_, rk) and torch.equal(ov, rv)
    print(f"layout={'compact' if stride is None else 'strided'}: {'OK' if good else 'MISMATCH'} "
          f"max|dk|={(ok_.float() - rk.float()).abs().nan_to_num(1e9).max().item():.3g}")
    ok &= good
print("PASS" if ok else "FAIL")
