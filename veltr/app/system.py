"""Hardware and solver detection, so the UI can state exactly what will run where."""
from __future__ import annotations

import ctypes
import functools
import os
import platform
import shutil
import subprocess
import sys
import threading
import time


def physical_cores() -> int:
    n = os.cpu_count() or 1
    try:
        if sys.platform.startswith("linux"):
            cores = set()
            phys = core = None
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("physical id"):
                        phys = line.split(":")[1].strip()
                    elif line.startswith("core id"):
                        core = line.split(":")[1].strip()
                    elif not line.strip() and core is not None:
                        cores.add((phys, core))
                        phys = core = None
            if cores:
                return len(cores)
    except OSError:
        pass
    # Hybrid Intel parts (e.g. i7-12800H: 6P+8E, 20 threads) – logical/2 is a conservative guess
    return max(1, n // 2) if n >= 8 else n


def memory() -> dict:
    """Total and available physical memory in bytes."""
    try:
        if sys.platform == "win32":
            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return {"total": int(m.ullTotalPhys), "available": int(m.ullAvailPhys)}
        if sys.platform.startswith("linux"):
            info = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    k, v = line.split(":", 1)
                    info[k] = int(v.split()[0]) * 1024
            total = info.get("MemTotal", 0)
            # containers: respect the cgroup limit when it is lower
            for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
                try:
                    with open(p) as f:
                        v = f.read().strip()
                    if v.isdigit() and 0 < int(v) < total:
                        total = int(v)
                except OSError:
                    pass
            return {"total": total, "available": min(info.get("MemAvailable", total), total)}
        if sys.platform == "darwin":
            total = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], timeout=5))
            return {"total": total, "available": total // 2}
    except Exception:
        pass
    return {"total": 0, "available": 0}


def _run(cmd: list[str], timeout: float = 5.0) -> str | None:
    try:
        flags = 0x08000000 if sys.platform == "win32" else 0  # CREATE_NO_WINDOW
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, creationflags=flags)
        return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def gpus() -> list[dict]:
    out = []
    smi = shutil.which("nvidia-smi")
    if smi:
        txt = _run([smi, "--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv,noheader,nounits"])
        for line in (txt or "").strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                out.append({"vendor": "NVIDIA", "name": parts[0], "memory_bytes": int(float(parts[1])) * 1024 ** 2,
                            "driver": parts[2], "compute_capability": parts[3] if len(parts) > 3 else None})
    return out


def _module(name: str) -> str | None:
    try:
        mod = __import__(name)
        return getattr(mod, "__version__", "installed")
    except Exception:
        return None


def cuda_compute() -> dict:
    """GPU compute backends usable by the solvers (CuPy for the GPU LBM kernels)."""
    v = _module("cupy")
    if not v:
        return {"available": False, "reason": "CuPy is not installed (pip install cupy-cuda12x) - solvers use the CPU."}
    try:
        import cupy
        n = cupy.cuda.runtime.getDeviceCount()
        return {"available": n > 0, "backend": f"CuPy {v}", "devices": n}
    except Exception as e:  # driver missing etc.
        return {"available": False, "reason": f"CuPy present but CUDA unavailable: {e}"}


_solver_cache: dict = {}
_solver_lock = threading.Lock()


def forget_solvers() -> None:
    """Detect solvers again on the next request (after their settings change)."""
    with _solver_lock:
        _solver_cache.clear()


def solvers(refresh: bool = False) -> dict:
    """External solver and optional library availability (OpenFOAM detection can take seconds, so it is cached)."""
    with _solver_lock:
        if _solver_cache and not refresh:
            return _solver_cache
        t0 = time.time()
        res = {}
        try:
            from ..cfd.openfoam.runner import find_openfoam
            env = find_openfoam()
            if env:
                res["openfoam"] = {"available": True, "mode": env.mode, "version": env.version(), "fork": env.fork()}
                if env.fork() == "foundation":
                    res["openfoam"].update(available=False, reason="Foundation fork detected; install the ESI release (openfoam.com).")
            else:
                res["openfoam"] = {"available": False, "reason": "Not found. Windows: install OpenFOAM (ESI) in WSL2 "
                                                                   "(Ubuntu: apt install openfoam2406-default) - see README."}
        except Exception as e:
            res["openfoam"] = {"available": False, "reason": str(e)}
        try:
            from ..structural.calculix import find_ccx
            ccx = find_ccx()
            res["calculix"] = {"available": bool(ccx), "command": " ".join(ccx) if ccx else None,
                               **({} if ccx else {"reason": "ccx not on PATH (optional: Veltr's own FEM solver is used)."})}
        except Exception as e:
            res["calculix"] = {"available": False, "reason": str(e)}
        for mod, label, why in (("gmsh", "gmsh", "needed for STEP/IGES import and volume meshing of CAD (pip install gmsh)"),
                                ("numba", "numba", "needed for the LBM CFD solver and fast kernels (pip install numba)"),
                                ("pyamg", "pyamg", "multigrid for structural models above 150,000 unknowns, which otherwise use the much slower "
                                          "Jacobi-CG (included in the app; pip install pyamg)"),
                                ("webview", "pywebview", "optional native window; the browser is used otherwise")):
            v = _module(mod)
            res[label] = {"available": bool(v), "version": v} if v else {"available": False, "reason": why}
        res["gpu_compute"] = cuda_compute()
        res["detect_seconds"] = round(time.time() - t0, 2)
        _solver_cache.clear()
        _solver_cache.update(res)
        return res


@functools.lru_cache(maxsize=1)
def cpu_name() -> str:
    name = platform.processor()
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        elif sys.platform == "win32":
            txt = _run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"])
            if txt:
                return txt.strip()
    except Exception:
        pass
    return name or platform.machine()


def info(refresh_solvers: bool = False) -> dict:
    return {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cpu": cpu_name(),
        "logical_cores": os.cpu_count(),
        "physical_cores": physical_cores(),
        "memory": memory(),
        "gpus": gpus(),
        "solvers": solvers(refresh_solvers),
    }


def default_threads(setting: int = 0) -> int:
    return setting if setting and setting > 0 else physical_cores()
