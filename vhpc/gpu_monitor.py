"""Background sampler for GPU utilization via NVML (pip install nvidia-ml-py).

* gpu_util  : % of time one or more kernels were executing (SM activity proxy)
* mem_util  : % of time device memory was being read/written (memory-bandwidth proxy)
For exact DRAM bytes/throughput per kernel, use Nsight Compute (see README).
"""
from __future__ import annotations

import threading
import time


class GPUMonitor:
    def __init__(self, device_index: int = 0, interval: float = 0.02):
        self.interval, self.samples, self._stop = interval, [], threading.Event()
        self.ok = False
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._h = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            self.ok = True
        except Exception:  # noqa: BLE001 - NVML missing (CPU box, no driver, no package)
            self._nvml = None

    def _loop(self):
        while not self._stop.is_set():
            u = self._nvml.nvmlDeviceGetUtilizationRates(self._h)
            mem = self._nvml.nvmlDeviceGetMemoryInfo(self._h)
            self.samples.append((u.gpu, u.memory, mem.used / 2**20))
            time.sleep(self.interval)

    def __enter__(self):
        self.samples.clear()
        self._stop.clear()
        if self.ok:
            self._t = threading.Thread(target=self._loop, daemon=True)
            self._t.start()
        return self

    def __exit__(self, *exc):
        if self.ok:
            self._stop.set()
            self._t.join()

    def summary(self) -> dict:
        if not self.samples:
            return {"gpu_util_pct": None, "mem_bw_util_pct": None, "nvml_mem_used_mb": None}
        g = [s[0] for s in self.samples]
        m = [s[1] for s in self.samples]
        return {"gpu_util_pct": sum(g) / len(g), "mem_bw_util_pct": sum(m) / len(m),
                "nvml_mem_used_mb": max(s[2] for s in self.samples)}

    @staticmethod
    def device_name() -> str:
        try:
            import torch
            return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        except Exception:  # noqa: BLE001
            return "unknown"
