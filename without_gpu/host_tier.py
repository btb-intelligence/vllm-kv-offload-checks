"""Run vLLM's OffloadingConnector on the CPU backend, to test it end to end without a GPU.

The "device" is host memory here, so a transfer is a memmove. Everything else is the real server: the scheduler, the
connector, the CPU tier and the model. Loaded in every vLLM process as a general plugin once this folder is installed.

HOST_TIER_BREAK=1 returns zeros from the tier instead of what was stored. A check of restored values has to fail with it.
"""

import ctypes
import os
import time

import numpy as np
from vllm.platforms import PlatformEnum
from vllm.v1.kv_offload.cpu.engines.base import CopyBatch, CopyEngine, CopyStream
from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime, RuntimeCapabilities
from vllm.v1.kv_offload.cpu.platforms.factory import DeviceRuntimeFactory

BREAK = bool(os.environ.get("HOST_TIER_BREAK"))


class HostStream(CopyStream):
    """Copies at once, so there is nothing to order or to wait for."""

    def __init__(self, device_to_cpu):
        self.device_to_cpu, self.seconds = device_to_cpu, 0.0

    def submit(self, batch, num_ops):
        start = time.perf_counter()
        ops = (a[:num_ops].tolist() for a in (batch.src_ptrs, batch.dst_ptrs, batch.sizes))
        for src, dst, size in zip(*ops, strict=True):
            ctypes.memmove(dst, src, size)
            if BREAK and not self.device_to_cpu:
                ctypes.memset(dst, 0, size)
        self.seconds = time.perf_counter() - start

    def done(self):
        return True

    def elapsed_seconds(self):
        return self.seconds

    def wait_for_compute(self):
        pass

    def make_compute_wait(self):
        pass

    def wait_for(self, previous):
        pass

    def abort(self):
        pass

    def synchronize(self):
        pass


class HostEngine(CopyEngine):
    def __init__(self, device_to_cpu):
        self.device_to_cpu = device_to_cpu

    def new_stream(self):
        return HostStream(self.device_to_cpu)

    def new_batch(self, num_ops):
        return CopyBatch(*(np.empty(num_ops, dtype=np.uint64) for _ in range(3)))


class HostRuntime(DeviceRuntime):
    capabilities = RuntimeCapabilities(cpu_offload=True)

    def create_copy_engine(self, *, device_to_cpu, host_memory_is_pinned, page_sizes):
        return HostEngine(device_to_cpu)


def register():
    if PlatformEnum.CPU not in DeviceRuntimeFactory._registry:
        DeviceRuntimeFactory.register(PlatformEnum.CPU, "host_tier", "HostRuntime")
