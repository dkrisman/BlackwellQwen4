# Scoring-only floor: same tile loop as _qwen4_exp_qsa_stream_block_topk_kernel, running max instead of top-k sorts.
import torch, triton, triton.language as tl
@triton.jit
def score_only(query, key_cache, page_table, complete_blocks, out, num_heads, head_dim, page_size,
               sqn, sqh, sqd, skn, skd, BLOCK_N: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr, QG: tl.constexpr):
    row = tl.program_id(0) * QG
    qo = tl.arange(0, QG)
    complete = tl.load(complete_blocks + row + qo)
    block_end = tl.max(complete, axis=0)
    ho = tl.arange(0, BLOCK_H * QG)
    hm = ho % BLOCK_H < num_heads
    best = tl.zeros((QG,), tl.float32)
    for ts in range(0, block_end, BLOCK_N):
        ids = ts + tl.arange(0, BLOCK_N); m = ids < block_end
        pages = tl.load(page_table + ids // page_size, mask=m, other=0).to(tl.int64)
        slots = pages * page_size + ids % page_size
        s = tl.zeros((BLOCK_H * QG, BLOCK_N), tl.float32)
        for d0 in range(0, head_dim, BLOCK_D):
            do = d0 + tl.arange(0, BLOCK_D)
            q = tl.load(query + (row + ho[:, None] // BLOCK_H) * sqn + (ho[:, None] % BLOCK_H) * sqh + do[None, :] * sqd, mask=hm[:, None], other=0.0)
            k = tl.load(key_cache + slots[None, :] * skn + do[:, None] * skd, mask=m[None, :], other=0.0)
            s = tl.dot(q, k, acc=s, out_dtype=tl.float32, input_precision="ieee")
        s = tl.sum(tl.reshape(tl.where(hm[:, None], tl.maximum(s, 0.0), 0.0), (QG, BLOCK_H, BLOCK_N)), axis=1)
        best = tl.maximum(best, tl.max(tl.where(ids[None, :] < complete[:, None], s, 0.0), axis=1))
    tl.store(out + row + qo, best)
ROWS, H, D, PS, NB = 8192, 4, 128, 64, 200_000
pages = (NB + PS - 1) // PS
q = torch.randn(ROWS, H, D, device="cuda", dtype=torch.bfloat16)
kc = torch.randn(pages * PS, 1, D, device="cuda", dtype=torch.bfloat16)
pt = torch.randperm(pages, device="cuda", dtype=torch.int32)
comp = (NB - ROWS // 4 + torch.arange(ROWS, device="cuda", dtype=torch.int32) // 4).contiguous()
out = torch.empty(ROWS, device="cuda", dtype=torch.float32)
for bn, qg, nw in [(512, 4, 8), (256, 8, 4), (256, 16, 8), (128, 16, 4)]:
    f = lambda: score_only[(ROWS // qg,)](q, kc, pt, comp, out, H, D, PS, q.stride(0), q.stride(1), q.stride(2), kc.stride(0), kc.stride(2),
                                          BLOCK_N=bn, BLOCK_H=4, BLOCK_D=32, QG=qg, num_warps=nw, num_stages=1)
    f(); torch.cuda.synchronize(); s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
    for _ in range(3): f()
    e.record(); torch.cuda.synchronize(); print(f"score-only bn{bn} qg{qg} nw{nw}: {s.elapsed_time(e)/3:.1f} ms")
