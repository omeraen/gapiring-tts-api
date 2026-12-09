"""CUDA setup using NVIDIA wheels and the host driver."""

from __future__ import annotations

import ctypes
import os
import subprocess
from functools import cache
from importlib import metadata
from pathlib import Path

import onnxruntime as ort

CUDA_PROVIDER = "CUDAExecutionProvider"
CPU_PROVIDER = "CPUExecutionProvider"
CUDA_DEVICE_ID = 0


def _ort_info() -> str:
    return (f"onnxruntime {ort.__version__} at {Path(ort.__file__).parent} "
            f"(CUDA build {getattr(ort, 'cuda_version', None)!r})")


def _build_missing_driver(provider: Path) -> bool:
    site_packages = Path(ort.__file__).parent.parent
    library_dirs = (provider.parent, site_packages / "nvidia/cu13/lib", site_packages / "nvidia/cudnn/lib")
    env = {**os.environ, "LD_LIBRARY_PATH": os.pathsep.join(map(str, library_dirs))}
    result = subprocess.run(["ldd", str(provider)], env=env, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"ldd failed for {provider.name}: {result.stderr.strip()}")
    missing = {line.split("=>", 1)[0].strip() for line in result.stdout.splitlines() if "=> not found" in line}
    unexpected = missing - {"libcuda.so.1"}
    if unexpected:
        raise RuntimeError(f"Unresolved CUDA provider dependencies: {', '.join(sorted(unexpected))}")
    return "libcuda.so.1" in missing


def check_libraries(*, allow_missing_driver: bool = False) -> ctypes.CDLL:
    """Validate CUDA libraries; only image builds may lack libcuda.so.1."""
    try:
        cpu_version = metadata.version("onnxruntime")
    except metadata.PackageNotFoundError:
        pass
    else:
        raise RuntimeError(
            f"CPU-only onnxruntime {cpu_version} is installed; it shares the onnxruntime "
            "Python module with onnxruntime-gpu. Install only the GPU distribution."
        )

    try:
        gpu_version = metadata.version("onnxruntime-gpu")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError("The required onnxruntime-gpu distribution is not installed.") from exc

    if ort.__version__ != gpu_version:
        raise RuntimeError(f"{_ort_info()} does not match onnxruntime-gpu {gpu_version}.")
    if str(getattr(ort, "cuda_version", "")).split(".")[0] != "13":
        raise RuntimeError(f"{_ort_info()} is not the required CUDA 13.x build.")
    available = ort.get_available_providers()
    if CUDA_PROVIDER not in available:
        raise RuntimeError(f"{_ort_info()} has no {CUDA_PROVIDER}; available providers: {available}.")

    try:
        # Explicitly search the pinned NVIDIA site-packages wheels first.
        ort.preload_dlls(directory="")
        provider = Path(ort.__file__).parent / "capi" / "libonnxruntime_providers_cuda.so"
        missing_driver = allow_missing_driver and _build_missing_driver(provider)
        if not missing_driver:
            ctypes.CDLL(str(provider))
        cudart = ctypes.CDLL("libcudart.so.13")
        if missing_driver:
            print("CUDA EP link dependencies checked; libcuda.so.1 will be supplied by the host at runtime.")
        return cudart
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(
            f"{_ort_info()}: the CUDA provider libraries failed to load: {exc}. "
            "Check the CUDA 13.x and cuDNN 9 NVIDIA wheels, NVIDIA driver and container GPU reservation."
        ) from exc


@cache
def require_cuda() -> ctypes.CDLL:
    cudart = check_libraries()
    visible = (f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}, "
               f"NVIDIA_VISIBLE_DEVICES={os.environ.get('NVIDIA_VISIBLE_DEVICES')!r}")
    try:
        count = ctypes.c_int()
        cudart.cudaGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        cudart.cudaGetDeviceCount.restype = ctypes.c_int
        status = cudart.cudaGetDeviceCount(ctypes.byref(count))
        if status:
            cudart.cudaGetErrorString.argtypes = [ctypes.c_int]
            cudart.cudaGetErrorString.restype = ctypes.c_char_p
            message = cudart.cudaGetErrorString(status)
            detail = message.decode(errors="replace") if message else f"CUDA error {status}"
            raise RuntimeError(f"cudaGetDeviceCount failed: {detail} (code {status}).")
    except (OSError, RuntimeError, AttributeError) as exc:
        raise RuntimeError(
            f"{_ort_info()}: cannot access a CUDA GPU: {exc} ({visible}). "
            "Check nvidia-smi, the NVIDIA driver, and the container GPU reservation."
        ) from exc

    if count.value <= CUDA_DEVICE_ID:
        raise RuntimeError(
            f"{_ort_info()}: {count.value} CUDA device(s) visible; "
            f"device {CUDA_DEVICE_ID} is required ({visible}). "
            "Check nvidia-smi and the container GPU reservation."
        )
    return cudart
