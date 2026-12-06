### Checklist

- [x] I searched existing issues before filing this report (get_mempolicy, mempolicy, SYS_NICE, seccomp, NUMA node).
- Hardware: I hit this on an RTX PRO 6000 Blackwell, which is not a supported GPU. The failing call does not depend on the GPU, though. The reproduction below needs no GPU, and the code path is the same on H100/B200.
- CUDA 13.0, driver 580.196.11.

### Summary

Since #4163 (bind the Host L2 and snapshot pools to the GPU's NUMA node), the server fails at startup in a container started without `--privileged` or `--cap-add SYS_NICE`:

```
  File ".../tokenspeed/runtime/cache/l2/executor.py", line 599, in __init__
    self.host_storage = HostCacheStorage(
  File ".../tokenspeed/runtime/cache/host_storage.py", line 309, in __init__
    self.host_buffer = allocate_host_buffer(
  File ".../tokenspeed/runtime/cache/host_allocation.py", line 88, in allocate_host_buffer
    with pages_on_node(numa_node):
  File ".../tokenspeed/runtime/cache/host_allocation.py", line 125, in pages_on_node
    raise OSError(ctypes.get_errno(), "get_mempolicy failed")
PermissionError: [Errno 1] get_mempolicy failed
```

Cause: Docker's default seccomp profile allows `get_mempolicy` / `set_mempolicy` / `mbind` only when the container has `CAP_SYS_NICE`; without it they return EPERM. `pages_on_node` runs whenever the GPU reports a host NUMA node (`CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID` >= 0, which includes single-socket hosts that report node 0). The L2 executor calls it for the Host L2 buffer and the snapshot arena, so `--disable-kvstore` does not avoid it. Kubernetes `RuntimeDefault` seccomp profiles are usually derived from the same Docker/containerd profile, so pods are likely affected too (not tested).

The getting-started guide uses `docker run --privileged`, which hides this. The NUMA section of `docs/configuration/scheduler-memory.md` mentions libnuma but not the capability, and the error does not name the cause. Expected: either a startup error that says what to do, or docs that list `--cap-add SYS_NICE` as required.

### Reproduction

Server: any `tokenspeed serve` in a container started without `--privileged` / `--cap-add SYS_NICE` on a host whose GPU reports a NUMA node.

Minimal (no GPU, no model; the same libnuma call `pages_on_node` makes). `IMAGE` is any image with libnuma; I used our source build of `5284403b5`:

```bash
IMAGE=<tokenspeed image>
T='import ctypes, ctypes.util
n = ctypes.CDLL(ctypes.util.find_library("numa"), use_errno=True)
mode = ctypes.c_int(); mask = (ctypes.c_ulong * 16)()
print("rc", n.get_mempolicy(ctypes.byref(mode), mask, 1025, None, 0), "errno", ctypes.get_errno())'
docker run --rm --entrypoint python3 $IMAGE -c "$T"                                      # rc -1 errno 1 (EPERM)
docker run --rm --cap-add SYS_NICE --entrypoint python3 $IMAGE -c "$T"                   # rc 0 errno 0
docker run --rm --security-opt seccomp=unconfined --entrypoint python3 $IMAGE -c "$T"    # rc 0 errno 0
```

With `--cap-add SYS_NICE` the server starts and serves normally.

### Suggested fix

Both are small, and I can send a PR if you want one:

1. In `pages_on_node`, raise an error that names the cause when `get_mempolicy` fails with EPERM, e.g. "get_mempolicy is not permitted: binding Host memory to NUMA node N needs CAP_SYS_NICE under the container's seccomp profile (docker run --cap-add SYS_NICE)". This keeps the explicit failure #4163 chose.
2. Add one sentence to the NUMA binding section of `docs/configuration/scheduler-memory.md` (and the Docker run notes) saying that containers need `--cap-add SYS_NICE` (or `--privileged`).

### Environment

Source build at `5284403b5` (includes #4163). `host_allocation.py` is unchanged on main at `42ec3329a`. The minimal reproduction above is independent of the build.

- Docker 29.10.1, default seccomp profile
- RTX PRO 6000 Blackwell Workstation, driver 580.196.11, CUDA 13.0

_AI-assisted (Claude Code). I reproduced both results above._
