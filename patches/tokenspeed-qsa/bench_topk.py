import itertools, sys, torch, triton
from tokenspeed_kernel.ops.attention.qsa.triton import _qwen4_exp_qsa_stream_block_topk_kernel as K
torch.manual_seed(0)
dev = "cuda"
ROWS, H, D, TOPK, PS = 8192, 4, 128, 512, 64
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
pages = (NB + PS - 1) // PS
q = torch.randn(ROWS, H, D, device=dev, dtype=torch.bfloat16)
kc = torch.randn(pages * PS, 1, D, device=dev, dtype=torch.bfloat16)
pt = torch.randperm(pages, device=dev, dtype=torch.int32)[None, :].contiguous()
req = torch.zeros(ROWS, device=dev, dtype=torch.int32)
comp = (NB - ROWS // 4 + torch.arange(ROWS, device=dev, dtype=torch.int32) // 4).contiguous()  # causal-ish frontier
def run(bn, qg, nw, ns=1):
    out = torch.empty(ROWS, TOPK, device=dev, dtype=torch.int32)
    K[(ROWS // qg,)](q, kc, pt, req, comp, out, H, D, pages * PS, PS,
        q.stride(0), q.stride(1), q.stride(2), kc.stride(0), kc.stride(2), pt.stride(0), out.stride(0),
        BLOCK_TOPK=TOPK, BLOCK_N=bn, BLOCK_H=triton.next_power_of_2(H), BLOCK_D=32, QUERY_GROUP_SIZE=qg,
        ENABLE_PDL=False, num_warps=nw, num_stages=ns)
    return out
def t(f):
    f(); torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
    for _ in range(3): f()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / 3
ref = run(512, 4, 8).sort(dim=1).values
print(f"blocks {NB}: default bn512 qg4 nw8 = {t(lambda: run(512,4,8)):.1f} ms")
for bn, qg, nw in itertools.product([128, 256, 512, 1024], [1, 2, 4, 8], [4, 8, 16]):
    if (bn, qg, nw) == (512, 4, 8): continue
    try:
        ms = t(lambda: run(bn, qg, nw))
        same = torch.equal(run(bn, qg, nw).sort(dim=1).values, ref)
        print(f"bn{bn:<5} qg{qg:<2} nw{nw:<3} {ms:7.1f} ms {'' if same else 'MISMATCH'}", flush=True)
    except Exception as ex:
        print(f"bn{bn:<5} qg{qg:<2} nw{nw:<3} fail {type(ex).__name__}: {str(ex)[:80]}", flush=True)
