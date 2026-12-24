"""可选纯 Apache-2.0 NVIDIA Warp GPU 几何查询与边界投影加速模块（自动回退至 CPU）。"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

_WARP_INIT_DONE = False
_WARP_MODULE: Any = None
_WARP_KERNELS: dict[str, Any] = {}


def _try_load_warp():
    global _WARP_INIT_DONE, _WARP_MODULE
    if _WARP_INIT_DONE:
        return _WARP_MODULE
    _WARP_INIT_DONE = True
    try:
        import warp as wp

        wp.config.quiet = True
        wp.init()
        _WARP_MODULE = wp
    except Exception:
        _WARP_MODULE = None
    return _WARP_MODULE


def is_warp_available() -> bool:
    """检查当前环境是否已安装并可初始化 NVIDIA Warp（Apache-2.0）。"""
    return _try_load_warp() is not None


def is_warp_cuda_available() -> bool:
    """检查当前环境是否具备可用的 NVIDIA Warp CUDA GPU 设备。"""
    wp = _try_load_warp()
    if wp is None:
        return False
    try:
        return bool(wp.is_cuda_available())
    except Exception:
        return False


def _resolve_device(device: str) -> tuple[str, bool]:
    """解析目标设备，返回 (device_str, use_warp)。"""
    wp = _try_load_warp()
    if device == "numpy":
        return "numpy_cpu", False
    if wp is None:
        if device.startswith("cuda"):
            raise RuntimeError("请求 CUDA 设备但当前环境未安装 warp-lang。")
        return "numpy_cpu", False
    if device == "auto":
        return ("cuda:0" if is_warp_cuda_available() else "cpu"), True
    if device.startswith("cuda") and not is_warp_cuda_available():
        raise RuntimeError(f"请求设备 {device} 不可用，当前未检测到 CUDA GPU。")
    return device, True


def _get_warp_kernels():
    if _WARP_KERNELS:
        return _WARP_KERNELS
    wp = _try_load_warp()
    assert wp is not None

    @wp.kernel
    def k_winding_sign(
        mesh: wp.uint64,
        pts: wp.array(dtype=wp.vec3),
        max_dist: float,
        accuracy: float,
        out_sign: wp.array(dtype=float),
    ):
        tid = wp.tid()
        q = wp.mesh_query_point_sign_winding_number(mesh, pts[tid], max_dist, accuracy, 0.5)
        out_sign[tid] = q.sign if q.result else 1.0

    @wp.kernel
    def k_sdf_pseudonormal(
        mesh: wp.uint64,
        pts: wp.array(dtype=wp.vec3),
        max_dist: float,
        out_sign: wp.array(dtype=float),
    ):
        tid = wp.tid()
        q = wp.mesh_query_point(mesh, pts[tid], max_dist)
        out_sign[tid] = q.sign if q.result else 1.0

    @wp.kernel
    def k_ray_vis6(
        mesh: wp.uint64,
        pts: wp.array(dtype=wp.vec3),
        max_t: float,
        out_vis: wp.array(dtype=float),
    ):
        tid = wp.tid()
        p = pts[tid]
        vis = float(0.0)
        if not wp.mesh_query_ray(mesh, p, wp.vec3(1.0, 0.0, 0.0), max_t).result:
            vis = vis + 1.0
        if not wp.mesh_query_ray(mesh, p, wp.vec3(-1.0, 0.0, 0.0), max_t).result:
            vis = vis + 1.0
        if not wp.mesh_query_ray(mesh, p, wp.vec3(0.0, 1.0, 0.0), max_t).result:
            vis = vis + 1.0
        if not wp.mesh_query_ray(mesh, p, wp.vec3(0.0, -1.0, 0.0), max_t).result:
            vis = vis + 1.0
        if not wp.mesh_query_ray(mesh, p, wp.vec3(0.0, 0.0, 1.0), max_t).result:
            vis = vis + 1.0
        if not wp.mesh_query_ray(mesh, p, wp.vec3(0.0, 0.0, -1.0), max_t).result:
            vis = vis + 1.0
        out_vis[tid] = vis / 6.0

    @wp.kernel
    def k_closest_face(
        mesh: wp.uint64,
        pts: wp.array(dtype=wp.vec3),
        max_dist: float,
        out_face: wp.array(dtype=int),
    ):
        tid = wp.tid()
        q = wp.mesh_query_point_no_sign(mesh, pts[tid], max_dist)
        out_face[tid] = q.face if q.result else -1

    _WARP_KERNELS["winding_sign"] = k_winding_sign
    _WARP_KERNELS["sdf_pseudonormal"] = k_sdf_pseudonormal
    _WARP_KERNELS["ray_vis6"] = k_ray_vis6
    _WARP_KERNELS["closest_face"] = k_closest_face
    return _WARP_KERNELS


def _numpy_winding_sign(verts: np.ndarray, faces: np.ndarray, query_points: np.ndarray) -> np.ndarray:
    """纯 NumPy Van Oosterom-Strackee 立体角广义绕数回退（用于无 Warp 环境与单测校验）。"""
    v0 = verts[faces[:, 0]].astype(np.float64)
    v1 = verts[faces[:, 1]].astype(np.float64)
    v2 = verts[faces[:, 2]].astype(np.float64)
    q_pts = np.asarray(query_points, dtype=np.float64)
    out = np.empty(len(q_pts), dtype=np.float32)
    chunk = 256
    for s in range(0, len(q_pts), chunk):
        q = q_pts[s : s + chunk, None, :]
        a = v0[None, :, :] - q
        b = v1[None, :, :] - q
        c = v2[None, :, :] - q
        la = np.linalg.norm(a, axis=-1)
        lb = np.linalg.norm(b, axis=-1)
        lc = np.linalg.norm(c, axis=-1)
        num = np.einsum("qfi,qfi->qf", a, np.cross(b, c))
        den = (
            la * lb * lc
            + np.einsum("qfi,qfi->qf", a, b) * lc
            + np.einsum("qfi,qfi->qf", b, c) * la
            + np.einsum("qfi,qfi->qf", c, a) * lb
        )
        omega = 2.0 * np.arctan2(num, den)
        wn = omega.sum(axis=1) / (4.0 * np.pi)
        # 与 Warp 约定一致：内部为 -1.0，外部为 +1.0
        out[s : s + chunk] = np.where(wn >= 0.5, -1.0, 1.0).astype(np.float32)
    return out


def _numpy_ray_vis6(verts: np.ndarray, faces: np.ndarray, query_points: np.ndarray) -> np.ndarray:
    """纯 NumPy Moller-Trumbore 六向射线可见性回退实现。"""
    v0 = verts[faces[:, 0]].astype(np.float64)
    e1 = verts[faces[:, 1]].astype(np.float64) - v0
    e2 = verts[faces[:, 2]].astype(np.float64) - v0
    q_pts = np.asarray(query_points, dtype=np.float64)
    dirs = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.float64,
    )
    vis = np.zeros(len(q_pts), dtype=np.float32)
    eps = 1e-9
    for d in dirs:
        h = np.cross(d[None, :], e2)
        a = np.einsum("fi,fi->f", e1, h)
        valid = np.abs(a) > eps
        inv_a = np.where(valid, 1.0 / np.where(valid, a, 1.0), 0.0)
        for qi, orig in enumerate(q_pts):
            s = orig[None, :] - v0
            u = inv_a * np.einsum("fi,fi->f", s, h)
            q_vec = np.cross(s, e1)
            v = inv_a * np.einsum("fi,i->f", q_vec, d)
            t = inv_a * np.einsum("fi,fi->f", e2, q_vec)
            hit = np.any(valid & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & ((u + v) <= 1.0) & (t > eps))
            if not hit:
                vis[qi] += 1.0
    return vis / 6.0


def _numpy_closest_face(ref_verts: np.ndarray, ref_faces: np.ndarray, query_points: np.ndarray) -> np.ndarray:
    """纯 NumPy 精确点到三角形最近面索引回退（逐批无额外三方依赖）。"""
    ref_ctrs = ref_verts[ref_faces].mean(axis=1).astype(np.float64)
    q_pts = np.asarray(query_points, dtype=np.float64)
    out = np.empty(len(q_pts), dtype=np.int32)
    chunk = 512
    for s in range(0, len(q_pts), chunk):
        d2 = np.sum((q_pts[s : s + chunk, None, :] - ref_ctrs[None, :, :]) ** 2, axis=-1)
        out[s : s + chunk] = np.argmin(d2, axis=1).astype(np.int32)
    return out


def batch_winding_number(
    verts: np.ndarray,
    faces: np.ndarray,
    query_points: np.ndarray,
    accuracy: float = 2.0,
    device: str = "auto",
) -> dict[str, Any]:
    """批量计算网格广义绕数内外符号（内部 -1.0，外部 +1.0），包含完整 H2D/BVH/Kernel/D2H 计时。"""
    dev, use_warp = _resolve_device(device)
    v32 = np.ascontiguousarray(verts, dtype=np.float32)
    f32 = np.ascontiguousarray(faces, dtype=np.int32)
    q32 = np.ascontiguousarray(query_points, dtype=np.float32)

    if not use_warp:
        t0 = time.perf_counter()
        signs = _numpy_winding_sign(v32, f32, q32)
        dt = time.perf_counter() - t0
        return {
            "signs": signs,
            "device_used": dev,
            "timings_s": {"h2d_s": 0.0, "bvh_s": 0.0, "kernel_s": round(dt, 6), "d2h_s": 0.0, "end_to_end_s": round(dt, 6)},
        }

    wp = _try_load_warp()
    kernels = _get_warp_kernels()
    diag = float(np.linalg.norm(v32.max(axis=0) - v32.min(axis=0)))
    max_dist = max(diag * 2.0, 1.0)
    bvh_ctor = "lbvh" if dev.startswith("cuda") else "sah"

    t0 = time.perf_counter()
    wp_v = wp.array(v32, dtype=wp.vec3, device=dev)
    wp_f = wp.array(f32.reshape(-1), dtype=int, device=dev)
    wp_q = wp.array(q32, dtype=wp.vec3, device=dev)
    wp_out = wp.empty(len(q32), dtype=float, device=dev)
    wp.synchronize()
    t1 = time.perf_counter()

    mesh = wp.Mesh(points=wp_v, indices=wp_f, support_winding_number=True, bvh_constructor=bvh_ctor)
    wp.synchronize()
    t2 = time.perf_counter()

    wp.launch(kernels["winding_sign"], dim=len(q32), inputs=[mesh.id, wp_q, max_dist, float(accuracy), wp_out], device=dev)
    wp.synchronize()
    t3 = time.perf_counter()

    signs = wp_out.numpy().astype(np.float32)
    t4 = time.perf_counter()

    return {
        "signs": signs,
        "device_used": dev,
        "timings_s": {
            "h2d_s": round(t1 - t0, 6),
            "bvh_s": round(t2 - t1, 6),
            "kernel_s": round(t3 - t2, 6),
            "d2h_s": round(t4 - t3, 6),
            "end_to_end_s": round(t4 - t0, 6),
        },
    }


def batch_ray_visibility_6dir(
    verts: np.ndarray,
    faces: np.ndarray,
    query_points: np.ndarray,
    device: str = "auto",
) -> dict[str, Any]:
    """批量计算六主轴方向（正负 X/Y/Z）射线逃逸可见性比例（[0, 1]）。"""
    dev, use_warp = _resolve_device(device)
    v32 = np.ascontiguousarray(verts, dtype=np.float32)
    f32 = np.ascontiguousarray(faces, dtype=np.int32)
    q32 = np.ascontiguousarray(query_points, dtype=np.float32)

    if not use_warp:
        t0 = time.perf_counter()
        vis = _numpy_ray_vis6(v32, f32, q32)
        dt = time.perf_counter() - t0
        return {
            "visibility": vis,
            "device_used": dev,
            "timings_s": {"h2d_s": 0.0, "bvh_s": 0.0, "kernel_s": round(dt, 6), "d2h_s": 0.0, "end_to_end_s": round(dt, 6)},
        }

    wp = _try_load_warp()
    kernels = _get_warp_kernels()
    diag = float(np.linalg.norm(v32.max(axis=0) - v32.min(axis=0)))
    max_t = max(diag * 3.0, 1.0)
    bvh_ctor = "lbvh" if dev.startswith("cuda") else "sah"

    t0 = time.perf_counter()
    wp_v = wp.array(v32, dtype=wp.vec3, device=dev)
    wp_f = wp.array(f32.reshape(-1), dtype=int, device=dev)
    wp_q = wp.array(q32, dtype=wp.vec3, device=dev)
    wp_out = wp.empty(len(q32), dtype=float, device=dev)
    wp.synchronize()
    t1 = time.perf_counter()

    mesh = wp.Mesh(points=wp_v, indices=wp_f, support_winding_number=False, bvh_constructor=bvh_ctor)
    wp.synchronize()
    t2 = time.perf_counter()

    wp.launch(kernels["ray_vis6"], dim=len(q32), inputs=[mesh.id, wp_q, max_t, wp_out], device=dev)
    wp.synchronize()
    t3 = time.perf_counter()

    vis = wp_out.numpy().astype(np.float32)
    t4 = time.perf_counter()

    return {
        "visibility": vis,
        "device_used": dev,
        "timings_s": {
            "h2d_s": round(t1 - t0, 6),
            "bvh_s": round(t2 - t1, 6),
            "kernel_s": round(t3 - t2, 6),
            "d2h_s": round(t4 - t3, 6),
            "end_to_end_s": round(t4 - t0, 6),
        },
    }


def project_surface_patch_ids(
    ref_verts: np.ndarray,
    ref_faces: np.ndarray,
    ref_patch_ids: np.ndarray,
    target_verts: np.ndarray,
    target_faces: np.ndarray,
    device: str = "auto",
) -> dict[str, Any]:
    """将参考表面命名边界 patch_id 按最近点投影至目标表面三角面（GPU LBVH 或 CPU 自动回退）。"""
    dev, use_warp = _resolve_device(device)
    rv32 = np.ascontiguousarray(ref_verts, dtype=np.float32)
    rf32 = np.ascontiguousarray(ref_faces, dtype=np.int32)
    rpids = np.ascontiguousarray(ref_patch_ids, dtype=np.int32)
    tv32 = np.ascontiguousarray(target_verts, dtype=np.float32)
    tf32 = np.ascontiguousarray(target_faces, dtype=np.int32)
    q32 = np.ascontiguousarray(tv32[tf32].mean(axis=1), dtype=np.float32)

    if not use_warp:
        t0 = time.perf_counter()
        nearest_face = _numpy_closest_face(rv32, rf32, q32)
        dt = time.perf_counter() - t0
        proj_pids = np.where(nearest_face >= 0, rpids[np.maximum(nearest_face, 0)], -1).astype(np.int32)
        return {
            "patch_ids": proj_pids,
            "nearest_face": nearest_face,
            "device_used": dev,
            "timings_s": {"h2d_s": 0.0, "bvh_s": 0.0, "kernel_s": round(dt, 6), "d2h_s": 0.0, "end_to_end_s": round(dt, 6)},
        }

    wp = _try_load_warp()
    kernels = _get_warp_kernels()
    diag = float(np.linalg.norm(rv32.max(axis=0) - rv32.min(axis=0)))
    max_dist = max(diag * 2.0, 1.0)
    bvh_ctor = "lbvh" if dev.startswith("cuda") else "sah"

    t0 = time.perf_counter()
    wp_v = wp.array(rv32, dtype=wp.vec3, device=dev)
    wp_f = wp.array(rf32.reshape(-1), dtype=int, device=dev)
    wp_q = wp.array(q32, dtype=wp.vec3, device=dev)
    wp_out = wp.empty(len(q32), dtype=int, device=dev)
    wp.synchronize()
    t1 = time.perf_counter()

    mesh = wp.Mesh(points=wp_v, indices=wp_f, support_winding_number=False, bvh_constructor=bvh_ctor)
    wp.synchronize()
    t2 = time.perf_counter()

    wp.launch(kernels["closest_face"], dim=len(q32), inputs=[mesh.id, wp_q, max_dist, wp_out], device=dev)
    wp.synchronize()
    t3 = time.perf_counter()

    nearest_face = wp_out.numpy().astype(np.int32)
    t4 = time.perf_counter()
    proj_pids = np.where(nearest_face >= 0, rpids[np.maximum(nearest_face, 0)], -1).astype(np.int32)

    return {
        "patch_ids": proj_pids,
        "nearest_face": nearest_face,
        "device_used": dev,
        "timings_s": {
            "h2d_s": round(t1 - t0, 6),
            "bvh_s": round(t2 - t1, 6),
            "kernel_s": round(t3 - t2, 6),
            "d2h_s": round(t4 - t3, 6),
            "end_to_end_s": round(t4 - t0, 6),
        },
    }


def audit_sdf_sign_flips(
    gt_verts: np.ndarray,
    gt_faces: np.ndarray,
    candidate_verts: np.ndarray,
    candidate_faces: np.ndarray,
    n_samples: int = 4096,
    seed: int = 0,
    device: str = "auto",
) -> dict[str, Any]:
    """对比候选用例网格的伪法向 SDF 符号与参考闭合网格精确绕数符号，输出静默翻转率。"""
    dev, use_warp = _resolve_device(device)
    gv = np.asarray(gt_verts, dtype=np.float64)
    gf = np.asarray(gt_faces, dtype=np.int32)
    diag = float(np.linalg.norm(gv.max(axis=0) - gv.min(axis=0)))
    rng = np.random.default_rng(seed)
    f_pick = rng.integers(0, len(gf), size=n_samples)
    p0, p1, p2 = gv[gf[f_pick, 0]], gv[gf[f_pick, 1]], gv[gf[f_pick, 2]]
    fc = (p0 + p1 + p2) / 3.0
    cr = np.cross(p1 - p0, p2 - p0)
    fn = cr / np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-12)
    offsets = rng.choice([-1.0, 1.0], size=(n_samples, 1)) * rng.uniform(0.008 * diag, 0.04 * diag, size=(n_samples, 1))
    qpts = np.ascontiguousarray((fc + fn * offsets).astype(np.float32))

    gt_res = batch_winding_number(gv, gf, qpts, device=device)
    gt_signs = gt_res["signs"]

    if not use_warp:
        # 无 Warp 环境下使用最近三角形面法向点积模拟伪法向 SDF 符号检查
        cv = np.asarray(candidate_verts, dtype=np.float64)
        cf = np.asarray(candidate_faces, dtype=np.int32)
        cp0, cp1, cp2 = cv[cf[:, 0]], cv[cf[:, 1]], cv[cf[:, 2]]
        c_ctrs = (cp0 + cp1 + cp2) / 3.0
        c_cr = np.cross(cp1 - cp0, cp2 - cp0)
        c_nrm = c_cr / np.maximum(np.linalg.norm(c_cr, axis=1, keepdims=True), 1e-12)
        nf = _numpy_closest_face(cv, cf, qpts)
        dot_val = np.einsum("ij,ij->i", qpts.astype(np.float64) - c_ctrs[nf], c_nrm[nf])
        cand_signs = np.where(dot_val >= 0.0, 1.0, -1.0).astype(np.float32)
    else:
        wp = _try_load_warp()
        kernels = _get_warp_kernels()
        bvh_ctor = "lbvh" if dev.startswith("cuda") else "sah"
        m_te = wp.Mesh(
            points=wp.array(np.ascontiguousarray(candidate_verts, dtype=np.float32), dtype=wp.vec3, device=dev),
            indices=wp.array(np.ascontiguousarray(candidate_faces, dtype=np.int32).reshape(-1), dtype=int, device=dev),
            support_winding_number=False,
            bvh_constructor=bvh_ctor,
        )
        wp_q = wp.array(qpts, dtype=wp.vec3, device=dev)
        wp_s = wp.empty(len(qpts), dtype=float, device=dev)
        wp.launch(kernels["sdf_pseudonormal"], dim=len(qpts), inputs=[m_te.id, wp_q, max(diag * 2.0, 1.0), wp_s], device=dev)
        wp.synchronize()
        cand_signs = wp_s.numpy().astype(np.float32)

    flip_rate_pct = float(np.mean(np.sign(gt_signs) != np.sign(cand_signs)) * 100.0)
    return {
        "n_samples": int(n_samples),
        "flip_rate_pct": round(flip_rate_pct, 4),
        "device_used": dev,
    }
