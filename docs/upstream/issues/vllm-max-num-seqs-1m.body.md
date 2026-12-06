### Proposal to improve performance

On GPUs with >= 70 GiB, `get_batch_defaults` (`vllm/engine/arg_utils.py`) sets `max_num_seqs` to 1024 for both
`LLM` and the API server. `max_model_len` is not part of that choice, but several per-request buffers are allocated
`max_num_reqs x max_model_len` wide:

- `all_token_ids` (`v1/worker/gpu/states.py`), int32, pinned host memory (on the GPU when the speculator sets
  `prefer_dense_token_history`, e.g. `ngram_gpu`): 1024 x 1,048,576 x 4 B = 4 GiB.
- `prefill_positions` (`v1/worker/gpu/mm/rope.py`, M-RoPE models only), 3 rows x int32, pinned: 12 GiB, which shows up
  as a 16 GiB mapping.

At `max_model_len=1048576` a 96 GB GPU holds about 4 full-length requests in its KV cache, so 1024 slots can never be
used, but they still cost 18 GiB of pinned host memory and about 4.3 GiB of GPU memory. The GPU part comes mostly
from peak activation in profiling (4.18 -> 1.21 GiB) and CUDA graphs (2.72 -> 2.17 GiB).

**Measured on `vllm/vllm-openai:nightly` (f8d35134, 2026-12-05), Qwen/Qwen4-35B-A3B-FP8, RTX PRO 6000 Blackwell
96 GB, the same command twice, only `--max-num-seqs 128` added in the second run:**

```
vllm serve Qwen/Qwen4-35B-A3B-FP8 --max-model-len 1048576 --kv-cache-dtype fp8 --enable-prefix-caching \
  --trust-remote-code --disable-flashinfer-autotune --enable-auto-tool-choice --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
# env: VLLM_USE_RUST_FRONTEND=1; gpu_memory_utilization left at default
```

| | default (1024) | `--max-num-seqs 128` |
|---|---|---|
| peak activation | 4.18 GiB | 1.21 GiB |
| CUDA graph memory | 2.72 GiB | 2.17 GiB |
| Available KV cache memory | 50.72 GiB | 55.03 GiB |
| GPU KV cache size | 3,737,232 tokens | 4,314,259 tokens (+15.4%) |
| pinned host mappings in EngineCore (`/proc/PID/smaps`) | 16 + 32 + 4 GiB | 2 + 32 GiB |

The 32 GiB mapping is the PLE table, the same in both runs (#59848). Throughput did not change: decode 175 / 256 /
256 tok/s (story / code / math) in both; prefill at 8K-1M within 4%; 1M-token TTFT 52.6 vs 52.9 s; aggregate tok/s at
1 / 4 / 8 / 16 concurrent requests 161 / 441 / 706 / 1134 vs 162 / 466 / 722 / 1100 (single runs).

It scales with `max_model_len` and is not limited to this model:

| model, `max_model_len` | extra pinned host at 1024 (vs 128) | GPU KV tokens, 1024 -> 128 |
|---|---|---|
| Qwen4-35B-A3B-FP8, 262,144 | 4 + 1 GiB | 3,407,872 -> 3,802,883 (+11.6%) |
| Qwen4-35B-A3B-FP8, 524,288 | 8 + 2 GiB | 3,719,291 -> 4,154,883 (+11.7%) |
| Qwen4-35B-A3B-FP8, 1,048,576 | 16 + 4 GiB | 3,737,232 -> 4,314,259 (+15.4%) |
| nvidia/Gemma-4-31B-IT-NVFP4 (no M-RoPE), 262,144 | 1 GiB | 826,448 -> 898,647 (+8.7%) |
| Qwen4 + `ngram_gpu` (dense `all_token_ids`), 1,048,576 | 16 GiB host; the 4 GiB moves to the GPU | 3,840,642 -> 4,732,035 (+23.2%) |

With `ngram_gpu`, "consumed (weights + non-torch)" was 43.0 GiB vs 38.07 GiB at 128. Inside a 64 GiB container
limit, weight loading in the 1024 run reported `Available RAM: 0.60 GiB` (4.35 GiB at 128).

**Possible directions** (happy to go with whichever you prefer):

1. Bound the *default* by `max_model_len` in `_set_default_max_num_seqs_and_batched_tokens_args`, e.g.
   `min(default, max(1, 2**27 // max_model_len))`. That is 128 at 1M, 256 at 512K and 512 at 256K, with no change at
   <= 128K. An explicit `--max-num-seqs` is never changed. I have this as a ~7-line change with a config-level test
   and an `LLM`-level test. On nightly it gives exactly the `--max-num-seqs 128` numbers above at 1M, and +11.1% /
   +9.0% KV at 512K / 256K versus the 1024 default.
2. Exact-size pinning in `UvaBuffer`: saves only the rounding (4 of the 16 GiB), not the per-slot cost.
3. Stop sizing these per-request buffers by `max_model_len` in Model Runner V2 (larger change).

I did not find an existing issue on this. Adjacent: #59848 (PLE pinned table), #72043 (another persistent
per-request buffer, penalty counts).

### Report of performance regression

(leave empty)

### Misc discussion on performance

(leave empty)

### Your current environment (if you think it is necessary)

<details>
<summary>python collect_env.py (vllm/vllm-openai:nightly, f8d35134)</summary>

```text
Collecting environment information...
==============================
        System Info
==============================
OS                           : Ubuntu 24.04.4 LTS (x86_64)
GCC version                  : (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
Clang version                : Could not collect
CMake version                : Could not collect
Libc version                 : glibc-2.39

==============================
       PyTorch Info
==============================
PyTorch version              : 2.14.0+cu130
Is debug build               : False
CUDA used to build PyTorch   : 13.0
ROCM used to build PyTorch   : N/A
XPU used to build PyTorch    : N/A

==============================
      Python Environment
==============================
Python version               : 3.14.10 (main, Oct 26 2026, 15:29:55) [GCC 13.3.0] (64-bit runtime)
Python platform              : Linux-7.0.0-44-generic-x86_64-with-glibc2.39
    
==============================
       CUDA / GPU Info
==============================
Is CUDA available            : True
CUDA runtime version         : 13.2.86
CUDA_MODULE_LOADING set to   : 
GPU models and configuration : GPU 0: NVIDIA RTX PRO 6000 Blackwell Workstation Edition
Nvidia driver version        : 580.196.11
cuDNN version                : Could not collect
HIP runtime version          : N/A
MIOpen runtime version       : N/A
Is XNNPACK available         : False

==============================
          CPU Info
==============================
Architecture:                            x86_64
CPU op-mode(s):                          32-bit, 64-bit
Address sizes:                           48 bits physical, 48 bits virtual
Byte Order:                              Little Endian
CPU(s):                                  32
On-line CPU(s) list:                     0-31
Vendor ID:                               AuthenticAMD
Model name:                              AMD Ryzen 9 7950X3D 16-Core Processor
CPU family:                              25
Model:                                   97
Thread(s) per core:                      2
Core(s) per socket:                      16
Socket(s):                               1
Stepping:                                2
Frequency boost:                         enabled
CPU(s) scaling MHz:                      72%
CPU max MHz:                             5763.3560
CPU min MHz:                             416.6290
BogoMIPS:                                8399.98
Flags:                                   fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush mmx fxsr sse sse2 ht syscall nx mmxext fxsr_opt pdpe1gb rdtscp lm constant_tsc rep_good amd_lbr_v2 nopl xtopology nonstop_tsc cpuid extd_apicid aperfmperf rapl pni pclmulqdq monitor ssse3 fma cx16 sse4_1 sse4_2 movbe popcnt aes xsave avx f16c rdrand lahf_lm cmp_legacy svm extapic cr8_legacy abm sse4a misalignsse 3dnowprefetch osvw ibs skinit wdt tce topoext perfctr_core perfctr_nb bpext perfctr_llc mwaitx cpuid_fault cpb cat_l3 cdp_l3 hw_pstate ssbd mba perfmon_v2 ibrs ibpb stibp ibrs_enhanced vmmcall fsgsbase bmi1 avx2 smep bmi2 erms invpcid cqm rdt_a avx512f avx512dq rdseed adx smap avx512ifma clflushopt clwb avx512cd sha_ni avx512bw avx512vl xsaveopt xsavec xgetbv1 xsaves cqm_llc cqm_occup_llc cqm_mbm_total cqm_mbm_local user_shstk avx512_bf16 clzero irperf xsaveerptr rdpru wbnoinvd cppc arat npt lbrv svm_lock nrip_save tsc_scale vmcb_clean flushbyasid decodeassists pausefilter pfthreshold avic vgif x2avic v_spec_ctrl vnmi avx512vbmi umip pku ospke avx512_vbmi2 gfni vaes vpclmulqdq avx512_vnni avx512_bitalg avx512_vpopcntdq rdpid overflow_recov succor smca fsrm flush_l1d amd_lbr_pmc_freeze
Virtualization:                          AMD-V
L1d cache:                               512 KiB (16 instances)
L1i cache:                               512 KiB (16 instances)
L2 cache:                                16 MiB (16 instances)
L3 cache:                                128 MiB (2 instances)
NUMA node(s):                            1
NUMA node0 CPU(s):                       0-31
Vulnerability Gather data sampling:      Not affected
Vulnerability Ghostwrite:                Not affected
Vulnerability Indirect target selection: Not affected
Vulnerability Itlb multihit:             Not affected
Vulnerability L1tf:                      Not affected
Vulnerability Mds:                       Not affected
Vulnerability Meltdown:                  Not affected
Vulnerability Mmio stale data:           Not affected
Vulnerability Old microcode:             Not affected
Vulnerability Reg file data sampling:    Not affected
Vulnerability Retbleed:                  Not affected
Vulnerability Spec rstack overflow:      Mitigation; Safe RET
Vulnerability Spec store bypass:         Mitigation; Speculative Store Bypass disabled via prctl
Vulnerability Spectre v1:                Mitigation; usercopy/swapgs barriers and __user pointer sanitization
Vulnerability Spectre v2:                Mitigation; Enhanced / Automatic IBRS; IBPB conditional; STIBP always-on; PBRSB-eIBRS Not affected; BHI Not affected
Vulnerability Srbds:                     Not affected
Vulnerability Tsa:                       Mitigation; Clear CPU buffers
Vulnerability Tsx async abort:           Not affected
Vulnerability Vmscape:                   Mitigation; IBPB before exit to userspace

==============================
Versions of relevant libraries
==============================
[pip3] flashinfer-python==0.7.6.post1
[pip3] nccl-extensions==0.3.0
[pip3] nccl4py==0.7.0
[pip3] numpy==2.4.6
[pip3] nvidia-cublas==13.1.1.3
[pip3] nvidia-cuda-cccl==13.0.85
[pip3] nvidia-cuda-crt==13.0.88
[pip3] nvidia-cuda-cupti==13.0.85
[pip3] nvidia-cuda-nvcc==13.0.88
[pip3] nvidia-cuda-nvrtc==13.0.88
[pip3] nvidia-cuda-runtime==13.0.96
[pip3] nvidia-cudnn-cu13==9.24.0.43
[pip3] nvidia-cudnn-frontend==1.34.0
[pip3] nvidia-cufft==12.0.0.61
[pip3] nvidia-cufile==1.15.1.6
[pip3] nvidia-curand==10.4.0.35
[pip3] nvidia-cusolver==12.0.4.66
[pip3] nvidia-cusparse==12.6.3.3
[pip3] nvidia-cusparselt-cu13==0.8.1
[pip3] nvidia-cutlass-dsl==4.8.0
[pip3] nvidia-cutlass-dsl-libs-base==4.8.0
[pip3] nvidia-cutlass-dsl-libs-core==4.8.0
[pip3] nvidia-cutlass-dsl-libs-cu12==4.8.0
[pip3] nvidia-cutlass-dsl-libs-cu13==4.8.0
[pip3] nvidia-ml-py==13.615.71
[pip3] nvidia-nccl-cu13==2.31.2
[pip3] nvidia-nvjitlink==13.5.37
[pip3] nvidia-nvshmem-cu13==3.4.5
[pip3] nvidia-nvtx==13.0.85
[pip3] nvidia-nvvm==13.0.88
[pip3] pyzmq==27.3.0
[pip3] tokenspeed-triton==3.9.10.post20261028
[pip3] torch==2.14.0
[pip3] torch_c_dlpack_ext==0.1.5
[pip3] torchaudio==2.11.1
[pip3] torchcodec==1.0.0
[pip3] torchvision==0.29.2
[pip3] transformers==5.25.1
[pip3] triton==3.8.0
[conda] Could not collect

==============================
         vLLM Info
==============================
ROCM Version                 : Could not collect
vLLM Version                 : 0.35.0rc1.dev290+gf8d351340 (git sha: f8d351340)
vLLM Build Flags:
  CUDA Archs: 7.5 8.0 8.6 8.9 9.0 10.0 12.0; ROCm: Disabled; XPU: Disabled
GPU Topology:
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

==============================
     Environment Variables
==============================
NVIDIA_VISIBLE_DEVICES=void
VLLM_BUILD_URL=https://buildkite.com/vllm/release-v2/builds/12313
NVIDIA_REQUIRE_CUDA=cuda>=13.2 brand=unknown,driver>=535,driver<536 brand=grid,driver>=535,driver<536 brand=tesla,driver>=535,driver<536 brand=nvidia,driver>=535,driver<536 brand=quadro,driver>=535,driver<536 brand=quadrortx,driver>=535,driver<536 brand=nvidiartx,driver>=535,driver<536 brand=vapps,driver>=535,driver<536 brand=vpc,driver>=535,driver<536 brand=vcs,driver>=535,driver<536 brand=vws,driver>=535,driver<536 brand=cloudgaming,driver>=535,driver<536 brand=unknown,driver>=570,driver<571 brand=grid,driver>=570,driver<571 brand=tesla,driver>=570,driver<571 brand=nvidia,driver>=570,driver<571 brand=quadro,driver>=570,driver<571 brand=quadrortx,driver>=570,driver<571 brand=nvidiartx,driver>=570,driver<571 brand=vapps,driver>=570,driver<571 brand=vpc,driver>=570,driver<571 brand=vcs,driver>=570,driver<571 brand=vws,driver>=570,driver<571 brand=cloudgaming,driver>=570,driver<571 brand=unknown,driver>=580,driver<581 brand=grid,driver>=580,driver<581 brand=tesla,driver>=580,driver<581 brand=nvidia,driver>=580,driver<581 brand=quadro,driver>=580,driver<581 brand=quadrortx,driver>=580,driver<581 brand=nvidiartx,driver>=580,driver<581 brand=vapps,driver>=580,driver<581 brand=vpc,driver>=580,driver<581 brand=vcs,driver>=580,driver<581 brand=vws,driver>=580,driver<581 brand=cloudgaming,driver>=580,driver<581 brand=unknown,driver>=590,driver<591 brand=grid,driver>=590,driver<591 brand=tesla,driver>=590,driver<591 brand=nvidia,driver>=590,driver<591 brand=quadro,driver>=590,driver<591 brand=quadrortx,driver>=590,driver<591 brand=nvidiartx,driver>=590,driver<591 brand=vapps,driver>=590,driver<591 brand=vpc,driver>=590,driver<591 brand=vcs,driver>=590,driver<591 brand=vws,driver>=590,driver<591 brand=cloudgaming,driver>=590,driver<591
TORCH_CUDA_ARCH_LIST=7.5 8.0 8.6 8.9 9.0 10.0 12.0
NVIDIA_DRIVER_CAPABILITIES=compute,utility
VLLM_IMAGE_TAG=vllm/vllm-openai:nightly-f8d35134050854e7f3fabae9d16a070d98132e05
VLLM_USAGE_SOURCE=production-docker-image
CUDA_VERSION=13.2.1
VLLM_ENABLE_CUDA_COMPATIBILITY=0
VLLM_BUILD_PIPELINE=019d130e-464e-4ff7-b84b-492992c0c06b
LD_LIBRARY_PATH=/usr/local/lib/python3.14/dist-packages/cv2/../../lib64:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64
NVIDIA_CTK_LIBCUDA_DIR=/usr/lib/x86_64-linux-gnu
CUDA_HOME=/usr/local/cuda
CUDA_HOME=/usr/local/cuda
VLLM_CUDA_COMPATIBILITY_PATH=/usr/local/cuda/compat
VLLM_BUILD_COMMIT=f8d35134050854e7f3fabae9d16a070d98132e05
PYTORCH_NVML_BASED_CUDA_CHECK=1
TORCHINDUCTOR_COMPILE_THREADS=1
TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_root
VLLM_WORKER_MULTIPROC_METHOD=spawn
```

</details>

### Before submitting a new issue...

- [ ] Make sure you already searched for relevant issues, and asked the chatbot living at the bottom right corner of the [documentation page](https://docs.vllm.ai/en/latest/), which can answer lots of frequently asked questions.
