"""SharpCellWrap M2 Physics-AI 与 OpenFOAM 下游导出及独立契约验证模块。

遵循 2026 PhysicsNeMo (AeroZoo v1.3 / HiLiftAeroML / DoMINO) 与 OpenFOAM 多 solid STL 契约：
- 零 PyTorch 依赖读取 AeroZoo v1.3 DomainMesh TensorDict (.tar)、HiLiftAeroML 与 DrivAerML 命名网格
- 校验 VTP（CellData: patch_id/is_cap/cell_area/cell_normal + PointData: point_normal）与 OpenFOAM 多 solid STL
- 使用 VTK vtkStaticCellLocator 精确表面最近点评估命名边界组面积加权准确率
"""

from __future__ import annotations

import json
import os
import struct
import tarfile
import numpy as np

_DTYPE_MAP = {
    "torch.float32": np.float32,
    "torch.float64": np.float64,
    "torch.int32": np.int32,
    "torch.int64": np.int64,
    "torch.uint8": np.uint8,
}


def load_aerozoo_tar(tar_path: str):
    """直接用 NumPy 解析 PhysicsNeMo DomainMesh TensorDict 边界网格（零 PyTorch 依赖）。"""
    with tarfile.open(tar_path, "r") as tf:
        names = tf.getnames()
        root = names[0].split("/")[0]
        manifest = json.loads(tf.extractfile(f"{root}/case-manifest.json").read().decode("utf-8"))
        bnames = sorted({
            n.split("/boundaries/")[1].split("/")[0]
            for n in names
            if "/boundaries/" in n and len(n.split("/boundaries/")[1].split("/")) > 1
        })

        all_verts, all_faces, all_pids = [], [], []
        patch_names: dict[int, str] = {}
        v_offset = 0
        next_pid = 1

        for bname in bnames:
            meta_p = f"{root}/domain.pdmsh/_tensordict/boundaries/{bname}/_tensordict/meta.json"
            pts_p = f"{root}/domain.pdmsh/_tensordict/boundaries/{bname}/_tensordict/points.memmap"
            cls_p = f"{root}/domain.pdmsh/_tensordict/boundaries/{bname}/_tensordict/cells.memmap"
            if meta_p not in names or pts_p not in names or cls_p not in names:
                continue
            meta = json.loads(tf.extractfile(meta_p).read().decode("utf-8"))
            p_shape = tuple(meta["points"]["shape"])
            c_shape = tuple(meta["cells"]["shape"])
            if p_shape[0] == 0 or c_shape[0] == 0:
                continue
            p_dt = _DTYPE_MAP[meta["points"]["dtype"]]
            c_dt = _DTYPE_MAP[meta["cells"]["dtype"]]
            pts = np.frombuffer(tf.extractfile(pts_p).read(), dtype=p_dt).reshape(p_shape).astype(np.float32)
            cells = np.frombuffer(tf.extractfile(cls_p).read(), dtype=c_dt).reshape(c_shape).astype(np.int32)

            pid = next_pid
            next_pid += 1
            patch_names[pid] = bname
            all_verts.append(pts)
            all_faces.append(cells + v_offset)
            all_pids.append(np.full(len(cells), pid, dtype=np.int32))
            v_offset += len(pts)

    verts = np.vstack(all_verts).astype(np.float64)
    faces = np.vstack(all_faces).astype(np.int32)
    pids = np.concatenate(all_pids).astype(np.int32)
    return verts, faces, pids, patch_names, manifest


def load_multisolid_ascii_stl(stl_path: str):
    """流式解析多 solid ASCII STL，保留完整 solid 名称到 patch_id 映射。"""
    tri_pts = []
    tri_pids = []
    name_to_pid: dict[str, int] = {}
    patch_names: dict[int, str] = {}
    cur_pid = 1

    with open(stl_path, "r", encoding="utf-8", errors="ignore") as f:
        cur_tri = []
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            if s.startswith("solid "):
                sname = (s[6:].strip() or f"solid_{len(name_to_pid) + 1}").split()[0]
                if sname not in name_to_pid:
                    pid = len(name_to_pid) + 1
                    name_to_pid[sname] = pid
                    patch_names[pid] = sname
                cur_pid = name_to_pid[sname]
            elif s.startswith("vertex "):
                parts = s.split()
                cur_tri.append((float(parts[1]), float(parts[2]), float(parts[3])))
                if len(cur_tri) == 3:
                    tri_pts.append(cur_tri)
                    tri_pids.append(cur_pid)
                    cur_tri = []

    pts_f32 = np.asarray(tri_pts, dtype=np.float32).reshape(-1, 3)
    uniq, inv = np.unique(pts_f32.view(np.dtype((np.void, 12))), return_inverse=True)
    verts = uniq.view(np.float32).reshape(-1, 3).astype(np.float64)
    faces = inv.reshape(-1, 3).astype(np.int32)
    pids = np.asarray(tri_pids, dtype=np.int32)
    return verts, faces, pids, patch_names


def subdivide_midpoint_to_target(verts: np.ndarray, faces: np.ndarray, pids: np.ndarray, target_faces: int = 1050000):
    """确定性按面积降序中点细分最大三角形直至 >= target_faces，同时保留 patch_id。"""
    n = len(faces)
    if n >= target_faces:
        return verts, faces, pids
    need_split = min(n, (target_faces - n + 2) // 3)
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    order = np.argsort(-areas)
    split_idx = order[:need_split]
    keep_idx = order[need_split:]

    sf = faces[split_idx]
    sp = pids[split_idx]
    v0, v1, v2 = sf[:, 0], sf[:, 1], sf[:, 2]
    m01 = 0.5 * (verts[v0] + verts[v1])
    m12 = 0.5 * (verts[v1] + verts[v2])
    m20 = 0.5 * (verts[v2] + verts[v0])

    base = len(verts)
    k = len(split_idx)
    i01 = np.arange(base, base + k, dtype=np.int32)
    i12 = np.arange(base + k, base + 2 * k, dtype=np.int32)
    i20 = np.arange(base + 2 * k, base + 3 * k, dtype=np.int32)

    new_verts = np.vstack([verts, m01, m12, m20])
    f_sub = np.vstack([
        np.column_stack([v0, i01, i20]),
        np.column_stack([i01, v1, i12]),
        np.column_stack([i20, i12, v2]),
        np.column_stack([i01, i12, i20]),
    ])
    p_sub = np.concatenate([sp, sp, sp, sp])
    new_faces = np.vstack([faces[keep_idx], f_sub]).astype(np.int32)
    new_pids = np.concatenate([pids[keep_idx], p_sub]).astype(np.int32)
    return new_verts, new_faces, new_pids


def inject_industrial_dirty_defects(
    verts: np.ndarray,
    faces: np.ndarray,
    pids: np.ndarray,
    seed: int = 2026,
    drop_frac: float = 0.004,
    flip_frac: float = 0.10,
    dup_frac: float = 0.005,
    add_baffle: bool = True,
):
    """确定性注入真实工业脏网格缺陷（局部破洞、法向翻转、抖动重叠自交、-1 悬空薄片）。"""
    rng = np.random.default_rng(seed)
    n = len(faces)
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    diag = float(np.linalg.norm(hi - lo))
    ctr = 0.5 * (lo + hi)

    keep = np.ones(n, dtype=bool)
    if drop_frac > 0.0:
        uniq_pids, counts = np.unique(pids, return_counts=True)
        largest_pid = int(uniq_pids[np.argmax(counts)])
        cand = np.where(pids == largest_pid)[0]
        n_drop = max(2, int(round(drop_frac * len(cand))))
        if len(cand) > n_drop + 10:
            f_ctrs = verts[faces[cand]].mean(axis=1)
            n_seeds = 3
            per_seed = max(1, n_drop // n_seeds)
            seed_idxs = rng.choice(len(cand), size=min(n_seeds, len(cand)), replace=False)
            for si in seed_idxs:
                d2 = np.sum((f_ctrs - f_ctrs[si]) ** 2, axis=1)
                nearest = np.argpartition(d2, min(per_seed, len(cand) - 1))[:per_seed]
                keep[cand[nearest]] = False

    d_faces = faces[keep].copy()
    d_pids = pids[keep].copy()
    d_verts = verts.copy()

    if flip_frac > 0.0 and len(d_faces) > 0:
        fl = rng.random(len(d_faces)) < flip_frac
        tmp = d_faces[fl, 1].copy()
        d_faces[fl, 1] = d_faces[fl, 2]
        d_faces[fl, 2] = tmp

    if dup_frac > 0.0 and len(d_faces) > 0:
        n_dup = max(2, int(round(dup_frac * len(d_faces))))
        pick = rng.choice(len(d_faces), size=min(n_dup, len(d_faces)), replace=False)
        dup_v = d_verts[d_faces[pick]].reshape(-1, 3) + rng.normal(0.0, 1e-4 * diag, size=(len(pick) * 3, 3))
        base = len(d_verts)
        d_verts = np.vstack([d_verts, dup_v])
        dup_f = np.arange(base, base + len(pick) * 3, dtype=np.int32).reshape(-1, 3)
        d_faces = np.vstack([d_faces, dup_f])
        d_pids = np.concatenate([d_pids, d_pids[pick]])

    if add_baffle:
        s = 0.35 * diag
        bv = np.array([
            [ctr[0] - s, ctr[1] - s, hi[2] + 0.08 * diag],
            [ctr[0] + s, ctr[1] - s, hi[2] + 0.08 * diag],
            [ctr[0] + s, ctr[1] + s, hi[2] + 0.08 * diag],
            [ctr[0] - s, ctr[1] + s, hi[2] + 0.08 * diag],
        ], dtype=np.float64)
        base = len(d_verts)
        d_verts = np.vstack([d_verts, bv])
        bf = np.array([[base, base + 1, base + 2], [base, base + 2, base + 3]], dtype=np.int32)
        d_faces = np.vstack([d_faces, bf])
        d_pids = np.concatenate([d_pids, np.array([-1, -1], dtype=np.int32)])

    return d_verts, d_faces, d_pids


def write_binary_stl_and_sidecars(
    verts: np.ndarray,
    faces: np.ndarray,
    pids: np.ndarray,
    patch_names: dict[int, str],
    out_stl: str,
    out_fids: str | None = None,
    out_names: str | None = None,
) -> None:
    """向量化写出二进制 STL 及 .fids / .scwmap 边车文件。"""
    os.makedirs(os.path.dirname(os.path.abspath(out_stl)), exist_ok=True)
    n = len(faces)
    v32 = verts.astype(np.float32)
    p0, p1, p2 = v32[faces[:, 0]], v32[faces[:, 1]], v32[faces[:, 2]]
    cr = np.cross(p1 - p0, p2 - p0)
    nl = np.linalg.norm(cr, axis=1, keepdims=True)
    nrm = np.divide(cr, np.maximum(nl, 1e-12)).astype(np.float32)

    dt = np.dtype([("n", "<3f4"), ("v0", "<3f4"), ("v1", "<3f4"), ("v2", "<3f4"), ("attr", "<u2")])
    arr = np.empty(n, dtype=dt)
    arr["n"] = nrm
    arr["v0"] = p0
    arr["v1"] = p1
    arr["v2"] = p2
    arr["attr"] = 0

    hdr = b"SharpCellWrap M2 Physics-AI benchmark mesh".ljust(80, b"\x00")[:80]
    with open(out_stl, "wb") as f:
        f.write(hdr)
        f.write(struct.pack("<I", n))
        f.write(arr.tobytes())

    if out_fids:
        with open(out_fids, "w", encoding="utf-8") as f:
            f.write("\n".join(map(str, pids.tolist())) + "\n")
    if out_names:
        with open(out_names, "w", encoding="utf-8") as f:
            for pid, name in sorted(patch_names.items()):
                f.write(f"{pid} {name}\n")


def validate_vtp_physicsnemo(vtp_path: str, expected_faces: int) -> dict:
    """独立通过 PyVista/VTK 校验 PhysicsNeMo 表面网格 VTP 完整契约。"""
    import pyvista as pv

    mesh = pv.read(vtp_path)
    n_pts = int(mesh.n_points)
    n_cells = int(mesh.n_cells)
    pts = np.asarray(mesh.points, dtype=np.float64)
    finite_pts = bool(np.all(np.isfinite(pts)))
    has_pid = "patch_id" in mesh.cell_data
    has_cap = "is_cap" in mesh.cell_data
    has_area = "cell_area" in mesh.cell_data
    has_cnrm = "cell_normal" in mesh.cell_data
    has_pnrm = "point_normal" in mesh.point_data
    neg_baffle = int(np.sum(np.asarray(mesh.cell_data["patch_id"]) < 0)) if has_pid else -1
    n_caps = int(np.sum(np.asarray(mesh.cell_data["is_cap"]) > 0)) if has_cap else -1
    ok = (
        n_cells == expected_faces
        and n_pts > 0
        and finite_pts
        and has_pid
        and has_cap
        and has_area
        and has_cnrm
        and has_pnrm
        and neg_baffle == 0
    )
    return {
        "vtp_valid": ok,
        "n_points": n_pts,
        "n_cells": n_cells,
        "finite_points": finite_pts,
        "has_patch_id": has_pid,
        "has_is_cap": has_cap,
        "has_cell_area": has_area,
        "has_cell_normal": has_cnrm,
        "has_point_normal": has_pnrm,
        "baffle_leak_cells": neg_baffle,
        "cap_cells": n_caps,
        "file_mb": round(os.path.getsize(vtp_path) / (1024 * 1024), 2),
    }


def validate_openfoam_multisolid_stl(of_stl_path: str, expected_faces: int, expected_solid_names: list[str]) -> dict:
    """独立解析并验证 OpenFOAM triSurface 多 solid ASCII STL 结构与命名边界完整性。"""
    solids: dict[str, int] = {}
    stack: list[str] = []
    malformed = 0
    total_facets = 0
    with open(of_stl_path, "r", encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if s.startswith("solid "):
                name = s[6:].strip()
                stack.append(name)
                solids[name] = solids.get(name, 0)
            elif s.startswith("endsolid"):
                name = s[8:].strip()
                if not stack or stack[-1] != name:
                    malformed += 1
                else:
                    stack.pop()
            elif s.startswith("facet normal"):
                if not stack:
                    malformed += 1
                else:
                    solids[stack[-1]] += 1
                    total_facets += 1
    if stack:
        malformed += len(stack)

    present_expected = [nm for nm in expected_solid_names if solids.get(nm, 0) > 0]
    ok = (
        malformed == 0
        and total_facets == expected_faces
        and len(present_expected) == len(expected_solid_names)
    )
    return {
        "openfoam_valid": ok,
        "total_facets": total_facets,
        "malformed_blocks": malformed,
        "num_solids": len(solids),
        "expected_solids_present": f"{len(present_expected)}/{len(expected_solid_names)}",
        "solid_counts": solids,
        "file_mb": round(os.path.getsize(of_stl_path) / (1024 * 1024), 2),
    }


def evaluate_named_group_accuracy(
    out_stl_path: str,
    out_fids_path: str,
    ref_verts: np.ndarray,
    ref_faces: np.ndarray,
    ref_pids: np.ndarray,
    patch_names: dict[int, str],
) -> dict:
    """基于 VTK vtkStaticCellLocator 精确点到三角形最近表面投影评估命名边界组面积准确率。"""
    import pyvista as pv
    import vtk

    with open(out_stl_path, "rb") as f:
        f.read(80)
        nf = struct.unpack("<I", f.read(4))[0]
        raw = f.read(nf * 50)
    dt = np.dtype([("n", "<3f4"), ("v0", "<3f4"), ("v1", "<3f4"), ("v2", "<3f4"), ("attr", "<u2")])
    a = np.frombuffer(raw, dtype=dt)
    p0, p1, p2 = a["v0"].astype(np.float64), a["v1"].astype(np.float64), a["v2"].astype(np.float64)
    out_ctrs = (p0 + p1 + p2) / 3.0
    out_areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    out_pids = np.loadtxt(out_fids_path, dtype=np.int32)
    assert len(out_pids) == nf

    baffle_leak = int(np.sum(out_pids < 0))
    cap_mask = out_pids >= 10000
    body_mask = (out_pids >= 0) & (~cap_mask)

    pv_f = np.hstack([np.full((len(ref_faces), 1), 3, dtype=np.int32), ref_faces.astype(np.int32)]).ravel()
    ref_pd = pv.PolyData(ref_verts.astype(np.float64), pv_f)
    loc = vtk.vtkStaticCellLocator()
    loc.SetDataSet(ref_pd)
    loc.BuildLocator()

    q_pts = out_ctrs[body_mask]
    nn = np.empty(len(q_pts), dtype=np.int64)
    cp = [0.0, 0.0, 0.0]
    cid = vtk.mutable(0)
    sub = vtk.mutable(0)
    d2 = vtk.mutable(0.0)
    for i, q in enumerate(q_pts):
        loc.FindClosestPoint(q, cp, cid, sub, d2)
        nn[i] = cid.get()

    gt_pids = ref_pids[nn]
    pred_pids = out_pids[body_mask]
    w = out_areas[body_mask]

    match = pred_pids == gt_pids
    face_acc_pct = round(100.0 * float(np.mean(match)), 2) if len(match) else 0.0
    area_acc_pct = round(100.0 * float(np.sum(w[match]) / max(np.sum(w), 1e-12)), 2) if len(match) else 0.0

    per_group = {}
    for pid, name in sorted(patch_names.items()):
        gm = gt_pids == pid
        if np.any(gm):
            g_acc = round(100.0 * float(np.sum(w[gm & match]) / max(np.sum(w[gm]), 1e-12)), 2)
            per_group[name] = {
                "patch_id": int(pid),
                "out_tris": int(np.sum(pred_pids == pid)),
                "area_acc_pct": g_acc,
            }
    return {
        "body_tris": int(np.sum(body_mask)),
        "cap_tris": int(np.sum(cap_mask)),
        "baffle_leak_tris": baffle_leak,
        "face_acc_pct": face_acc_pct,
        "area_acc_pct": area_acc_pct,
        "per_group": per_group,
    }


def write_bc_manifest_json(
    out_path: str,
    case_id: str,
    dataset: str,
    license_str: str,
    unit_system: str,
    wrap_rec: dict,
    judge_rec: dict,
    group_eval: dict,
    vtp_chk: dict,
    of_chk: dict,
    patch_names: dict[int, str],
    artifacts: dict,
) -> dict:
    """写出标准化 PhysicsNeMo / OpenFOAM / SimReady 边界条件清单。"""
    simready_checks = {
        "strict_float32_watertight": bool(judge_rec.get("strict_pass")),
        "zero_self_intersections": judge_rec.get("self_intersect_faces") == 0,
        "positive_enclosed_volume": (judge_rec.get("signed_vol") or 0.0) > 0.0,
        "zero_baffle_leak": (group_eval or {}).get("baffle_leak_tris", 0) == 0,
        "vtp_physicsnemo_valid": bool((vtp_chk or {}).get("vtp_valid", False)),
        "openfoam_trisurface_valid": bool((of_chk or {}).get("openfoam_valid", False)),
    }
    manifest = {
        "schema_version": "sharpcellwrap.bc_manifest.v1_1",
        "case_id": case_id,
        "source_dataset": dataset,
        "dataset_license": license_str,
        "coordinate_unit": unit_system,
        "normal_convention": "outward_from_solid",
        "wrapper_license": "MIT",
        "simready_physicsnemo_ready": all(simready_checks.values()),
        "simready_checks": simready_checks,
        "geometry_summary": {
            "in_tris": wrap_rec.get("input_tris"),
            "out_tris": judge_rec.get("out_faces"),
            "out_verts": judge_rec.get("out_verts"),
            "signed_vol": judge_rec.get("signed_vol"),
            "hd_rms_pct": judge_rec.get("hd_rms_pct"),
            "wall_s": wrap_rec.get("wall_s"),
            "peak_rss_mb": wrap_rec.get("peak_rss_mb"),
        },
        "named_boundaries": {
            str(pid): {
                "bc_name": name,
                "openfoam_solid": name,
                "vtp_patch_id": int(pid),
                "eval": (group_eval or {}).get("per_group", {}).get(name, {}),
            }
            for pid, name in sorted(patch_names.items())
        },
        "artifacts": artifacts,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest
