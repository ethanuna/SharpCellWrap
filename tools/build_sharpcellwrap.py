"""SharpCellWrap 跨平台构建、规范门禁与回归测试一键驱动脚本。"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys


def _force_remove_readonly(func, path, _exc_info) -> None:
    os.chmod(path, stat.S_IWRITE)
    func(path)


REPO_ROOT = Path(__file__).resolve().parent.parent


def find_vs_root() -> Path | None:
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools"),
        Path(r"C:\Program Files\Microsoft Visual Studio\18\Community"),
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Professional"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise"),
    ]
    for c in candidates:
        if (c / "VC" / "Auxiliary" / "Build" / "vcvars64.bat").exists():
            return c
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if vswhere.exists():
        out = subprocess.check_output(
            [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
            text=True,
            errors="ignore",
        ).strip()
        if out and (Path(out) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat").exists():
            return Path(out)
    return None


def prepare_msvc_env(vs_root: Path, user_vcpkg_root: str) -> dict[str, str]:
    vcvars = vs_root / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    raw = subprocess.check_output(f'call "{vcvars}" >nul && set', shell=True, text=True, errors="ignore")
    env: dict[str, str] = {}
    for line in raw.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            env[k] = v
    if user_vcpkg_root:
        env["VCPKG_ROOT"] = user_vcpkg_root

    # 显式补齐最新 MSVC 14.*、Ninja 与 CMake 路径，避免 VS BuildTools 子环境缺失 cl.exe
    msvc_root = vs_root / "VC" / "Tools" / "MSVC"
    extra_paths: list[str] = []
    if msvc_root.exists():
        versions = sorted(p for p in msvc_root.iterdir() if p.is_dir() and p.name.startswith("14."))
        if versions:
            latest = versions[-1]
            extra_paths.append(str(latest / "bin" / "Hostx64" / "x64"))
            env["INCLUDE"] = f"{latest / 'include'};{env.get('INCLUDE', '')}"
            env["LIB"] = f"{latest / 'lib' / 'x64'};{env.get('LIB', '')}"
    ninja_dir = vs_root / "Common7" / "IDE" / "CommonExtensions" / "Microsoft" / "CMake" / "Ninja"
    if ninja_dir.exists():
        extra_paths.append(str(ninja_dir))
    if Path(r"D:\CMake\Install\bin").exists():
        extra_paths.append(r"D:\CMake\Install\bin")
    if user_vcpkg_root:
        vcpkg_bin = Path(user_vcpkg_root) / "installed" / "x64-windows" / "bin"
        if vcpkg_bin.exists():
            extra_paths.append(str(vcpkg_bin))
    if extra_paths:
        env["PATH"] = ";".join(extra_paths) + ";" + env.get("PATH", "")
    return env


def run_cmd(cmd: list[str], env: dict[str, str], cwd: Path) -> None:
    print(">>", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, env=env, cwd=str(cwd))
    if res.returncode != 0:
        sys.exit(res.returncode)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="SharpCellWrap 构建与全量回归测试驱动")
    parser.add_argument("--config", choices=["Release", "RelWithDebInfo", "Debug"], default="Release")
    parser.add_argument("--build-dir", type=Path, default=None, help="构建输出目录")
    parser.add_argument("--clean", action="store_true", help="清理后全量重编")
    parser.add_argument("--with-python", action="store_true", help="构建 nanobind 零拷贝 Python 扩展模块")
    parser.add_argument("--with-step-tool", action="store_true", help="构建可选隔离 OCCT STEP 离散工具")
    parser.add_argument("--fetch-cache-dir", type=Path, default=None, help="可选本地 FetchContent _deps 源码复用目录")
    parser.add_argument("--skip-tests", action="store_true", help="仅构建不执行 CTest")
    args = parser.parse_args()

    if args.with_python and os.name == "nt" and args.config == "Debug":
        print("错误：Windows 下 nanobind 禁止链接 python3xx_d.lib，请改用 --config Release 或 RelWithDebInfo。")
        return 2

    build_dir = args.build_dir or (REPO_ROOT / "build" / args.config.lower())
    if args.clean and build_dir.exists():
        shutil.rmtree(build_dir, onexc=_force_remove_readonly)
    build_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    user_vcpkg = env.get("VCPKG_ROOT", "")
    if os.name == "nt" and not user_vcpkg and Path(r"D:\Vcpkg\vcpkg").exists():
        user_vcpkg = r"D:\Vcpkg\vcpkg"
        env["VCPKG_ROOT"] = user_vcpkg

    if os.name == "nt":
        vs_root = find_vs_root()
        if vs_root is not None:
            env = prepare_msvc_env(vs_root, user_vcpkg)
        cmake_bin = shutil.which("cmake", path=env.get("PATH")) or r"D:\CMake\Install\bin\cmake.exe"
        ctest_bin = shutil.which("ctest", path=env.get("PATH")) or r"D:\CMake\Install\bin\ctest.exe"
    else:
        cmake_bin = shutil.which("cmake") or "cmake"
        ctest_bin = shutil.which("ctest") or "ctest"

    cmake_args = [
        cmake_bin,
        "-S", str(REPO_ROOT),
        "-B", str(build_dir),
        "-G", "Ninja",
        f"-DCMAKE_BUILD_TYPE={args.config}",
        "-DGEOGRAM_WITH_TETGEN=OFF",
        "-DGEOGRAM_WITH_TRIANGLE=OFF",
        "-DGEOGRAM_WITH_VORPALINE=OFF",
        "-DSCW_BUILD_TESTS=ON",
        f"-DSCW_BUILD_PYTHON={'ON' if args.with_python else 'OFF'}",
        f"-DSCW_BUILD_STEP_TOOL={'ON' if args.with_step_tool else 'OFF'}",
    ]

    if user_vcpkg:
        toolchain = Path(user_vcpkg) / "scripts" / "buildsystems" / "vcpkg.cmake"
        if toolchain.exists():
            cmake_args.append(f"-DCMAKE_TOOLCHAIN_FILE={toolchain.as_posix()}")

    if args.with_python:
        cmake_args.append(f"-DPython_EXECUTABLE={Path(sys.executable).as_posix()}")

    if args.fetch_cache_dir and args.fetch_cache_dir.exists():
        for names, var in [
            (("geogram-src", "geogram"), "FETCHCONTENT_SOURCE_DIR_GEOGRAM"),
            (("verdict-src", "verdict"), "FETCHCONTENT_SOURCE_DIR_VERDICT"),
            (("libigl_headers-src", "libigl"), "FETCHCONTENT_SOURCE_DIR_LIBIGL_HEADERS"),
            (("nanobind-src", "nanobind"), "FETCHCONTENT_SOURCE_DIR_NANOBIND"),
        ]:
            for dep in names:
                cand = args.fetch_cache_dir / dep
                if cand.exists():
                    cmake_args.append(f"-D{var}={cand.as_posix()}")
                    break

    if args.with_step_tool and os.name == "nt":
        occt_root = Path(os.environ.get("OCCT_ROOT", r"D:\Opencascade\opencascade-7.9.3-vc14-64"))
        if (occt_root / "inc" / "STEPControl_Reader.hxx").exists():
            cmake_args.append(f"-DOCCT_ROOT={occt_root.as_posix()}")

    run_cmd(cmake_args, env, REPO_ROOT)
    run_cmd([sys.executable, str(REPO_ROOT / "tools" / "check_repo_rules.py"), "--strict", "--build-dir", str(build_dir)], env, REPO_ROOT)
    run_cmd([cmake_bin, "--build", str(build_dir), "-j"], env, REPO_ROOT)

    if not args.skip_tests:
        run_cmd([ctest_bin, "--test-dir", str(build_dir), "--output-on-failure"], env, REPO_ROOT)

    print("SUCCESS: SharpCellWrap 构建、规范审计与 CTest 全部通过。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
