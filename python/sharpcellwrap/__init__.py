"""SharpCellWrap Python 工具包：封装零拷贝 C++17 扩展、独立 Oracle、Physics-AI/OpenFOAM 导出与留存门控。"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

_DLL_DIR_HANDLES: list[object] = []


def _register_windows_dll_dirs() -> None:
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    candidates: list[Path] = []
    for env_key in ("VCPKG_ROOT", "VCPKG_INSTALLATION_ROOT"):
        root = os.environ.get(env_key, "")
        if root:
            candidates.append(Path(root) / "installed" / "x64-windows" / "bin")
    for p in os.environ.get("PATH", "").split(os.pathsep):
        if p and (Path(p) / "embree4.dll").exists():
            candidates.append(Path(p))
    candidates.append(Path(__file__).resolve().parent)

    seen: set[Path] = set()
    for d in candidates:
        try:
            rd = d.resolve()
        except OSError:
            continue
        if rd in seen or not rd.exists():
            continue
        seen.add(rd)
        try:
            _DLL_DIR_HANDLES.append(os.add_dll_directory(str(rd)))
        except OSError:
            pass
        # 优先按依赖顺序预载 tbb12.dll 与 embree4.dll，规避 Conda/系统路径同名旧 DLL 抢占
        for dll_name in ("tbb12.dll", "embree4.dll"):
            dll_path = rd / dll_name
            if dll_path.exists():
                try:
                    ctypes.WinDLL(str(dll_path))
                except OSError:
                    pass


_register_windows_dll_dirs()

try:
    from . import _core as core
    from ._core import wrap_surface
except ImportError:
    core = None
    wrap_surface = None

from . import gpu_accel

__all__ = ["core", "wrap_surface", "gpu_accel"]
