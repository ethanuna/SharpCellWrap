"""可选 Apache-2.0 NVIDIA Warp GPU 算子与 CPU 自动回退等价性单元测试（职责标签：gpu_accel）。"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from sharpcellwrap import gpu_accel


def _make_unit_cube() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -Z (patch 0)
            [4, 5, 6], [4, 6, 7],  # +Z (patch 1)
            [0, 1, 5], [0, 5, 4],  # -Y (patch 2)
            [2, 3, 7], [2, 7, 6],  # +Y (patch 3)
            [0, 4, 7], [0, 7, 3],  # -X (patch 4)
            [1, 2, 6], [1, 6, 5],  # +X (patch 5)
        ],
        dtype=np.int32,
    )
    pids = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5], dtype=np.int32)
    return verts, faces, pids


def test_gpu_accel_numpy_fallback_correctness() -> None:
    verts, faces, pids = _make_unit_cube()
    q_pts = np.array(
        [
            [0.0, 0.0, 0.0],    # 内部
            [0.1, -0.2, 0.15],  # 内部
            [1.5, 0.0, 0.0],    # 外部
            [0.0, -2.0, 0.0],   # 外部
        ],
        dtype=np.float32,
    )

    wn = gpu_accel.batch_winding_number(verts, faces, q_pts, device="numpy")
    assert wn["device_used"] == "numpy_cpu"
    assert np.allclose(wn["signs"], np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float32))

    rv = gpu_accel.batch_ray_visibility_6dir(verts, faces, q_pts, device="numpy")
    assert rv["visibility"][0] == pytest.approx(0.0)
    assert rv["visibility"][2] >= 0.8

    proj = gpu_accel.project_surface_patch_ids(verts, faces, pids, verts, faces, device="numpy")
    assert np.array_equal(proj["patch_ids"], pids)

    # 翻转 50% 面法向应检出明显伪法向 SDF 翻转，闭合无翻转应为 0%
    clean_audit = gpu_accel.audit_sdf_sign_flips(verts, faces, verts, faces, n_samples=256, seed=7, device="numpy")
    assert clean_audit["flip_rate_pct"] == pytest.approx(0.0)
    flipped_faces = faces.copy()
    flipped_faces[::2] = flipped_faces[::2][:, [0, 2, 1]]
    dirty_audit = gpu_accel.audit_sdf_sign_flips(verts, faces, verts, flipped_faces, n_samples=256, seed=7, device="numpy")
    assert dirty_audit["flip_rate_pct"] > 25.0


@pytest.mark.skipif(not gpu_accel.is_warp_cuda_available(), reason="当前环境无 NVIDIA Warp CUDA GPU")
def test_gpu_accel_warp_cuda_equivalence() -> None:
    verts, faces, pids = _make_unit_cube()
    rng = np.random.default_rng(123)
    q_pts = rng.uniform(-1.2, 1.2, size=(512, 3)).astype(np.float32)

    wn_cpu = gpu_accel.batch_winding_number(verts, faces, q_pts, device="numpy")
    wn_gpu = gpu_accel.batch_winding_number(verts, faces, q_pts, device="cuda:0")
    assert wn_gpu["device_used"] == "cuda:0"
    assert float(np.mean(wn_cpu["signs"] == wn_gpu["signs"])) >= 0.995
    assert wn_gpu["timings_s"]["end_to_end_s"] > 0.0

    rv_cpu = gpu_accel.batch_ray_visibility_6dir(verts, faces, q_pts, device="numpy")
    rv_gpu = gpu_accel.batch_ray_visibility_6dir(verts, faces, q_pts, device="cuda:0")
    assert float(np.mean(np.abs(rv_cpu["visibility"] - rv_gpu["visibility"]))) < 0.01

    proj_gpu = gpu_accel.project_surface_patch_ids(verts, faces, pids, verts, faces, device="cuda:0")
    assert np.array_equal(proj_gpu["patch_ids"], pids)

    clean_audit = gpu_accel.audit_sdf_sign_flips(verts, faces, verts, faces, n_samples=512, seed=7, device="cuda:0")
    assert clean_audit["flip_rate_pct"] == pytest.approx(0.0)
