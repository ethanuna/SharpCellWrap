"""SharpCellWrap 百万面级子阶段性能剖析与 NVIDIA Warp GPU/CPU 端到端交替配对基准脚本。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
import time
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from sharpcellwrap import gpu_accel


def _load_binary_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import struct

    raw = path.read_bytes()
    n = struct.unpack_from("<I", raw, 80)[0]
    dt = np.dtype([("n", "<3f4"), ("v0", "<3f4"), ("v1", "<3f4"), ("v2", "<3f4"), ("attr", "<u2")])
    arr = np.frombuffer(raw, dtype=dt, count=n, offset=84)
    pts_all = np.concatenate([arr["v0"], arr["v1"], arr["v2"]], axis=0).astype(np.float32)
    uniq, inv = np.unique(pts_all.view(np.dtype((np.void, 12))).ravel(), return_inverse=True)
    verts = uniq.view(np.float32).reshape(-1, 3)
    faces = inv.reshape(3, n).T.astype(np.int32)
    return verts, faces


def run_operator_benchmark(
    mesh_stl: Path,
    n_queries: int,
    samples: int,
    seed: int = 42,
) -> dict:
    """在同一网格上对广义绕数、六向射线与最近点边界投影执行 GPU/CPU 交替配对计时（含完整 H2D/BVH/Kernel/D2H）。"""
    verts, faces = _load_binary_stl(mesh_stl)
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    rng = np.random.default_rng(seed)
    q_pts = rng.uniform(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo), size=(n_queries, 3)).astype(np.float32)
    pids = (np.arange(len(faces), dtype=np.int32) % 16)

    has_cuda = gpu_accel.is_warp_cuda_available()
    has_warp = gpu_accel.is_warp_available()
    cpu_dev = "cpu" if has_warp else "numpy"

    # JIT 预热不计入基准计时
    if has_cuda:
        _ = gpu_accel.batch_winding_number(verts, faces, q_pts[:128], device="cuda:0")
        _ = gpu_accel.batch_ray_visibility_6dir(verts, faces, q_pts[:128], device="cuda:0")
        _ = gpu_accel.project_surface_patch_ids(verts, faces, pids, verts, faces[:128], device="cuda:0")

    wn_gpu, wn_cpu, ray_gpu, ray_cpu, bc_gpu, bc_cpu = [], [], [], [], [], []
    sign_agree_pct = 100.0
    ray_mae = 0.0
    bc_agree_pct = 100.0

    for i in range(samples):
        if has_cuda:
            r_wg = gpu_accel.batch_winding_number(verts, faces, q_pts, device="cuda:0")
            r_wc = gpu_accel.batch_winding_number(verts, faces, q_pts, device=cpu_dev)
            wn_gpu.append(r_wg["timings_s"]["end_to_end_s"])
            wn_cpu.append(r_wc["timings_s"]["end_to_end_s"])
            if i == 0:
                sign_agree_pct = float(np.mean(r_wg["signs"] == r_wc["signs"]) * 100.0)

            r_rg = gpu_accel.batch_ray_visibility_6dir(verts, faces, q_pts, device="cuda:0")
            r_rc = gpu_accel.batch_ray_visibility_6dir(verts, faces, q_pts, device=cpu_dev)
            ray_gpu.append(r_rg["timings_s"]["end_to_end_s"])
            ray_cpu.append(r_rc["timings_s"]["end_to_end_s"])
            if i == 0:
                ray_mae = float(np.mean(np.abs(r_rg["visibility"] - r_rc["visibility"])))

            r_bg = gpu_accel.project_surface_patch_ids(verts, faces, pids, verts, faces, device="cuda:0")
            r_bc = gpu_accel.project_surface_patch_ids(verts, faces, pids, verts, faces, device=cpu_dev)
            bc_gpu.append(r_bg["timings_s"]["end_to_end_s"])
            bc_cpu.append(r_bc["timings_s"]["end_to_end_s"])
            if i == 0:
                bc_agree_pct = float(np.mean(r_bg["patch_ids"] == r_bc["patch_ids"]) * 100.0)
        else:
            r_wc = gpu_accel.batch_winding_number(verts, faces, q_pts, device=cpu_dev)
            wn_cpu.append(r_wc["timings_s"]["end_to_end_s"])
            r_rc = gpu_accel.batch_ray_visibility_6dir(verts, faces, q_pts, device=cpu_dev)
            ray_cpu.append(r_rc["timings_s"]["end_to_end_s"])
            r_bc = gpu_accel.project_surface_patch_ids(verts, faces, pids, verts, faces, device=cpu_dev)
            bc_cpu.append(r_bc["timings_s"]["end_to_end_s"])

    return {
        "mesh": mesh_stl.name,
        "tris": int(len(faces)),
        "queries": int(n_queries),
        "cuda_available": has_cuda,
        "wn_gpu_median_s": round(statistics.median(wn_gpu), 4) if wn_gpu else None,
        "wn_cpu_median_s": round(statistics.median(wn_cpu), 4),
        "wn_speedup_x": round(statistics.median(wn_cpu) / max(statistics.median(wn_gpu), 1e-6), 2) if wn_gpu else None,
        "wn_sign_agree_pct": round(sign_agree_pct, 4),
        "ray_gpu_median_s": round(statistics.median(ray_gpu), 4) if ray_gpu else None,
        "ray_cpu_median_s": round(statistics.median(ray_cpu), 4),
        "ray_speedup_x": round(statistics.median(ray_cpu) / max(statistics.median(ray_gpu), 1e-6), 2) if ray_gpu else None,
        "ray_mae": round(ray_mae, 6),
        "bc_gpu_median_s": round(statistics.median(bc_gpu), 4) if bc_gpu else None,
        "bc_cpu_median_s": round(statistics.median(bc_cpu), 4),
        "bc_speedup_x": round(statistics.median(bc_cpu) / max(statistics.median(bc_gpu), 1e-6), 2) if bc_gpu else None,
        "bc_agree_pct": round(bc_agree_pct, 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="SharpCellWrap NVIDIA Warp GPU/CPU 端到端算子交替配对基准")
    ap.add_argument("--mesh", type=Path, required=True, help="输入二进制 STL 网格路径")
    ap.add_argument("--queries", type=int, default=200000, help="空间查询点数（绕数与六向射线）")
    ap.add_argument("--samples", type=int, default=3, help="交替采样次数（默认 3 次取中位数）")
    ap.add_argument("--out-json", type=Path, default=None, help="可选结果 JSON 输出路径")
    args = ap.parse_args()

    t0 = time.perf_counter()
    report = run_operator_benchmark(args.mesh, args.queries, args.samples)
    report["benchmark_wall_s"] = round(time.perf_counter() - t0, 3)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
