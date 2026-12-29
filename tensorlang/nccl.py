"""NCCL gradient exchange for --ddp (TENSORLANG_DDP_NCCL=1, opt-in; needs TENSORLANG_DEVICE_GRADIENTS=1).

The gradients are packed into one device buffer, averaged by NCCL and handed back as DeviceGradients, so none of them is
downloaded. TCP (dist.py) still carries the overflow flag, and a signature of the exchange set so that ranks which
disagree fail with a DistError instead of hanging inside NCCL.

The library is TENSORLANG_NCCL_LIB, else the build made by tools/build_nccl.sh. If any rank cannot load or start it,
every rank stays on TCP. TENSORLANG_DDP_NCCL=check also runs the TCP average each step and compares the two bit for bit
(exact with 2 ranks; with more the summation order can differ).
"""
import atexit
import contextlib
import ctypes as C
import os
import sys
import time
import zlib
from types import SimpleNamespace

import numpy as np

from tensorlang import device_gradients, dist

DEFAULT_LIB = "~/.local/share/tensorlang/nccl/build/lib/libnccl.so.2"
_FLOAT, _SUM = 7, 0                              # ncclFloat, ncclSum

# Not ncclAvg: in 2.18 it differs from sum-then-divide in the last bit on tiny values. This is the TCP path's arithmetic.
_DIVIDE = r"""
extern "C" __global__ void divide(float *x, int n, float d) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] = x[i] / d;
}
"""

_state = None                                    # None: not started; False: use TCP; else the NCCL state
_checked = {"steps": 0, "wrong": 0}


class _UniqueId(C.Structure):
    _fields_ = [("internal", C.c_char * 128)]


def enabled():
    return os.environ.get("TENSORLANG_DDP_NCCL", "") not in ("", "0")


def _checking():
    return os.environ.get("TENSORLANG_DDP_NCCL") == "check"


def _say(comm, text):
    print(f"[dist rank {comm.rank}] {text}", file=sys.stderr, flush=True)


def _load():
    path = os.path.expanduser(os.environ.get("TENSORLANG_NCCL_LIB") or DEFAULT_LIB)
    lib = C.CDLL(path)
    lib.ncclGetErrorString.restype = C.c_char_p
    lib.ncclGetUniqueId.argtypes = [C.POINTER(_UniqueId)]
    lib.ncclCommInitRank.argtypes = [C.POINTER(C.c_void_p), C.c_int, _UniqueId, C.c_int]
    lib.ncclCommDestroy.argtypes = [C.c_void_p]
    lib.ncclAllReduce.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int, C.c_int, C.c_void_p, C.c_void_p]
    return lib, path


def _check(lib, code, what):
    if code:
        raise dist.DistError(f"{what} failed: {lib.ncclGetErrorString(code).decode()} ({code})")


@contextlib.contextmanager
def _own_context(cuda):
    """Around every NCCL call. NCCL uses the CUDA runtime, which can leave another context current (the device's primary
    one), and then kernels loaded in ours fail with 'invalid resource handle'. Work in two contexts is not ordered, so
    wait for ours before the call and for NCCL's after it, and only then switch back."""
    cuda.Context.synchronize()
    cuda.Context.get_current().push()             # a second entry on the stack: NCCL switches that one, and pop drops it
    try:
        yield
        cuda.Context.synchronize()
    finally:
        cuda.Context.pop()


def _all_ok(comm, ok):
    return bool(comm.all_reduce(np.array([1.0 if ok else 0.0]), "min")[0] > 0)


def _start(comm):
    """Collective: every rank returns a state, or every rank returns False."""
    error, lib, cuda, pool, path, module, divide = None, None, None, None, None, None, None
    try:
        import pycuda.compiler
        import pycuda.driver as cuda
        import pycuda.tools
        lib, path = _load()
        pool = pycuda.tools.DeviceMemoryPool()
        module = pycuda.compiler.SourceModule(_DIVIDE, options=["-ftz=false", "-prec-div=true"])
        divide = module.get_function("divide")
    except Exception as exc:                     # anything here means "cannot use NCCL", and the others must hear it
        error = exc
    if not _all_ok(comm, error is None):
        _say(comm, f"NCCL not used, staying on TCP: {error or 'another rank cannot load it'}")
        return False
    uid = _UniqueId()
    if comm.rank == 0:
        try:
            with _own_context(cuda):
                _check(lib, lib.ncclGetUniqueId(C.byref(uid)), "ncclGetUniqueId")
        except Exception as exc:                 # rank 0 must still broadcast, or the ranks get out of step
            error = exc
    raw = comm.broadcast(np.frombuffer(bytes(uid), dtype=np.uint8), src=0)
    if not _all_ok(comm, error is None):
        _say(comm, f"NCCL not used, staying on TCP: {error or 'rank 0 could not start it'}")
        return False
    try:
        uid = _UniqueId.from_buffer_copy(raw.tobytes())
        handle = C.c_void_p()
        with _own_context(cuda):
            _check(lib, lib.ncclCommInitRank(C.byref(handle), comm.world_size, uid, comm.rank), "ncclCommInitRank")
        # one small all-reduce, so a library that loads but cannot run is found before training depends on it
        probe, result = pool.allocate(4), pool.allocate(4)
        cuda.memcpy_htod(int(probe), np.ones(1, dtype=np.float32))
        with _own_context(cuda):
            _check(lib, lib.ncclAllReduce(int(probe), int(result), 1, _FLOAT, _SUM, handle, None), "ncclAllReduce")
    except Exception as exc:
        error = exc
    if not _all_ok(comm, error is None):
        _say(comm, f"NCCL not used, staying on TCP: {error or 'another rank could not start it'}")
        return False
    _say(comm, f"gradient exchange: NCCL ({path})")
    atexit.register(lib.ncclCommDestroy, handle)         # registered first, so it runs after the check's summary
    if _checking():
        atexit.register(lambda: _say(comm, f"NCCL check: {_checked['steps']} exchanges compared with TCP, "
                                           f"{_checked['wrong']} elements differ"))
    return SimpleNamespace(lib=lib, cuda=cuda, pool=pool, handle=handle, module=module, divide=divide)


def sync_gradients(comm, graph, names):
    """Average `names` through NCCL. Returns False, having changed nothing, when this exchange must go over TCP."""
    global _state
    if not device_gradients.enabled():
        return False
    if _state is None:
        _state = _start(comm)
    grads = [graph.gradients[n] for n in names]
    # the same answer on every rank: they run the same program
    if not _state or not names or not all(device_gradients.usable(g) for g in grads):
        return False
    s, cuda = _state, _state.cuda
    t0 = time.perf_counter()
    nbytes = sum(g.nbytes for g in grads)
    send, recv = s.pool.allocate(nbytes), s.pool.allocate(nbytes)
    pos = 0
    for g in grads:
        if device_gradients.is_gradient(g):
            cuda.memcpy_dtod(int(send) + pos, int(g.device_buffer), g.nbytes)
        else:
            cuda.memcpy_htod(int(send) + pos, np.ascontiguousarray(g))
        pos += g.nbytes
    if dist._PROFILE:
        cuda.Context.synchronize()
    t1 = time.perf_counter()

    signature = zlib.crc32(repr([(n, tuple(g.shape)) for n, g in zip(names, grads)]).encode())
    flags = comm.all_reduce(np.array([float(graph.overflow_detected), signature, -signature]), "max")
    if flags[1] != -flags[2]:
        raise dist.DistError("ranks disagree on which gradients to exchange (are they running the same program?)")
    with _own_context(cuda):
        _check(s.lib, s.lib.ncclAllReduce(int(send), int(recv), nbytes // 4, _FLOAT, _SUM, s.handle, None),
               "ncclAllReduce")
    s.divide(recv, np.int32(nbytes // 4), np.float32(comm.world_size),
             block=(256, 1, 1), grid=(min((nbytes // 4 + 255) // 256, 4096), 1, 1))
    cuda.Context.synchronize()
    t2 = time.perf_counter()

    if _checking():
        _compare(comm, s, send, recv, nbytes)
    dev = SimpleNamespace(cuda=cuda)
    averaged, pos = {}, 0
    for name, g in zip(names, grads):            # a buffer each: a DeviceGradient's buffer is never written again
        out = s.pool.allocate(g.nbytes)
        cuda.memcpy_dtod(int(out), int(recv) + pos, g.nbytes)
        averaged[name] = device_gradients.wrap(dev, name, g.shape, out)
        pos += g.nbytes
    graph.gradients.update(averaged)
    graph.overflow_detected = bool(flags[0] > 0)
    if dist._PROFILE:
        cuda.Context.synchronize()
        dist._record(t0, t1 - t0, t2 - t1, time.perf_counter() - t2, nbytes)
    return True


def _ulps(a, b):
    """Representable float32 steps between a and b, element by element."""
    def ordered(x):
        i = x.view(np.int32).astype(np.int64)
        return np.where(i < 0, -(i & 0x7FFFFFFF), i)
    return np.abs(ordered(a) - ordered(b))


def _compare(comm, s, send, recv, nbytes):
    cuda, count = s.cuda, nbytes // 4
    mine, got, summed = (np.empty(count, np.float32) for _ in range(3))
    cuda.memcpy_dtoh(mine, int(send))
    cuda.memcpy_dtoh(got, int(recv))
    total = comm.all_reduce(mine, "sum")
    expected = total / np.float32(comm.world_size)
    wrong = np.flatnonzero(expected.view(np.uint32) != got.view(np.uint32))
    _checked["steps"] += 1
    _checked["wrong"] += wrong.size
    # also a plain NCCL sum of the same input: does a difference come from the division, or from the reduction itself?
    out = s.pool.allocate(nbytes)
    with _own_context(cuda):
        _check(s.lib, s.lib.ncclAllReduce(int(send), int(out), count, _FLOAT, _SUM, s.handle, None), "ncclAllReduce")
    cuda.memcpy_dtoh(summed, int(out))
    sum_wrong = int(np.count_nonzero(total.view(np.uint32) != summed.view(np.uint32)))
    high, low = comm.all_reduce(mine, "max"), comm.all_reduce(mine, "min")       # with 2 ranks: the two inputs
    if wrong.size or sum_wrong:
        _say(comm, f"NCCL check: exchange {_checked['steps']}: average {wrong.size} and sum {sum_wrong} elements differ")
    if wrong.size:
        ulps = _ulps(expected[wrong], got[wrong])
        tiny = np.finfo(np.float32).tiny
        subnormal = sum((v[wrong] != 0) & (np.abs(v[wrong]) < tiny) for v in (high, low, expected)) > 0
        _say(comm, f"    largest difference {ulps.max()} ulp, median {int(np.median(ulps))}; "
                   f"{int(subnormal.sum())} involve subnormals; positions {wrong[0]}..{wrong[-1]} of {count}")
        for i in wrong[np.argsort(ulps)[::-1][:3]]:
            _say(comm, f"    [{i}] inputs {high[i]:.9g}, {low[i]:.9g}: tcp {expected[i]:.9g}, nccl {got[i]:.9g}")
