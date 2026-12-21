"""独立外部 float32 STL / Hausdorff / 尖锐折边 / 面片标签判定器（零自我验证）。

PyMeshLab 仅作为进程外独立验证 Oracle 使用，绝不链接进核心 MIT 静态库。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import numpy as np


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_sharp_edge_midpoints(verts: np.ndarray, faces: np.ndarray, angle_deg: float = 30.0) -> np.ndarray:
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    valid = fl[:, 0] > 1e-12
    fn = np.divide(fn, fl, out=np.zeros_like(fn), where=fl > 1e-12)

    edges: dict[tuple[int, int], list[int]] = {}
    for fi in np.nonzero(valid)[0]:
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            k = (u, v) if u < v else (v, u)
            edges.setdefault(k, []).append(int(fi))

    cos_thr = np.cos(np.deg2rad(angle_deg))
    mids = []
    for (u, v), flist in edges.items():
        if len(flist) == 2 and float(np.dot(fn[flist[0]], fn[flist[1]])) < cos_thr:
            mids.append(0.5 * (verts[u] + verts[v]))
    return np.asarray(mids, dtype=np.float64) if mids else np.zeros((0, 3))


def _seg_intersect_2d(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    def cr(u: np.ndarray, v: np.ndarray) -> float:
        return float(u[0] * v[1] - u[1] * v[0])

    r, s = b - a, d - c
    den = cr(r, s)
    if abs(den) < 1e-18:
        return False
    t = cr(c - a, s) / den
    u = cr(c - a, r) / den
    return -1e-12 <= t <= 1.0 + 1e-12 and -1e-12 <= u <= 1.0 + 1e-12


def _pt_in_tri_2d(p: np.ndarray, tri: np.ndarray) -> bool:
    def sgn(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((a[0] - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (a[1] - c[1]))

    d1, d2, d3 = sgn(p, tri[0], tri[1]), sgn(p, tri[1], tri[2]), sgn(p, tri[2], tri[0])
    has_neg = (d1 < -1e-12) or (d2 < -1e-12) or (d3 < -1e-12)
    has_pos = (d1 > 1e-12) or (d2 > 1e-12) or (d3 > 1e-12)
    return not (has_neg and has_pos)


def _exact_disjoint_tri_tri_f64(t1: np.ndarray, t2: np.ndarray) -> bool:
    """无公共顶点三角形的精确双精度相交复核，用于剔除 VCGlib Möller-1997 float32 共面误报。"""
    n1 = np.cross(t1[1] - t1[0], t1[2] - t1[0])
    n1_len = float(np.linalg.norm(n1))
    n2 = np.cross(t2[1] - t2[0], t2[2] - t2[0])
    n2_len = float(np.linalg.norm(n2))
    if n1_len < 1e-18 or n2_len < 1e-18:
        return True
    u1 = n1 / n1_len
    u2 = n2 / n2_len
    d2 = np.dot(t2 - t1[0], u1)
    d1 = np.dot(t1 - t2[0], u2)
    scale = max(float(np.linalg.norm(t1.max(0) - t1.min(0))), float(np.linalg.norm(t2.max(0) - t2.min(0))), 1e-12)
    eps = 1e-10 * scale

    if (np.all(d2 > eps) or np.all(d2 < -eps)) or (np.all(d1 > eps) or np.all(d1 < -eps)):
        return False

    if np.max(np.abs(d2)) <= eps and np.max(np.abs(d1)) <= eps:
        drop = int(np.argmax(np.abs(u1)))
        keep = [i for i in range(3) if i != drop]
        p1, p2 = t1[:, keep], t2[:, keep]
        for i in range(3):
            for j in range(3):
                if _seg_intersect_2d(p1[i], p1[(i + 1) % 3], p2[j], p2[(j + 1) % 3]):
                    return True
        return any(_pt_in_tri_2d(p, p2) for p in p1) or any(_pt_in_tri_2d(p, p1) for p in p2)

    def seg_tri(a: np.ndarray, b: np.ndarray, tri: np.ndarray, un: np.ndarray) -> bool:
        da = float(np.dot(a - tri[0], un))
        db = float(np.dot(b - tri[0], un))
        if (da > eps and db > eps) or (da < -eps and db < -eps):
            return False
        denom = da - db
        if abs(denom) < 1e-18:
            return False
        p = a + (da / denom) * (b - a)
        drop = int(np.argmax(np.abs(un)))
        keep = [i for i in range(3) if i != drop]
        return _pt_in_tri_2d(p[keep], tri[:, keep])

    for i in range(3):
        if seg_tri(t1[i], t1[(i + 1) % 3], t2, u2):
            return True
        if seg_tri(t2[i], t2[(i + 1) % 3], t1, u1):
            return True
    return False


def judge_stl_inproc(
    out_stl: str,
    ref_path: str = "-",
    clean_obj: str = "-",
    clean_fids_path: str = "-",
    meta_path: str = "-",
    out_fids_path: str = "-",
) -> dict:
    import pymeshlab
    from scipy.spatial import cKDTree

    if not os.path.exists(out_stl):
        return {"judge_ok": False, "strict_pass": False, "status_code": "missing_out_stl"}

    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(out_stl)
    m = ms.current_mesh()
    ov = np.asarray(m.vertex_matrix(), dtype=np.float64)
    of = np.asarray(m.face_matrix(), dtype=np.int32)
    out_v, out_f = int(len(ov)), int(len(of))
    if out_f == 0:
        return {"judge_ok": False, "out_verts": 0, "out_faces": 0, "strict_pass": False}

    topo = ms.get_topological_measures()
    ms.compute_selection_by_self_intersections_per_face()
    sel_arr = ms.current_mesh().face_selection_array()
    si_raw = int(sel_arr.sum())
    si_cnt = si_raw
    if 0 < si_raw <= 32:
        cand_idx = np.where(sel_arr)[0]
        true_bad: set[int] = set()
        for ii in range(len(cand_idx)):
            fi = int(cand_idx[ii])
            vi = set(of[fi].tolist())
            ti = ov[of[fi]]
            lo_i, hi_i = ti.min(0), ti.max(0)
            for jj in range(ii + 1, len(cand_idx)):
                fj = int(cand_idx[jj])
                vj = set(of[fj].tolist())
                tj = ov[of[fj]]
                if np.any(hi_i < tj.min(0) - 1e-6) or np.any(tj.max(0) < lo_i - 1e-6):
                    continue
                if len(vi & vj) > 0:
                    true_bad.add(fi)
                    true_bad.add(fj)
                elif _exact_disjoint_tri_tri_f64(ti, tj):
                    true_bad.add(fi)
                    true_bad.add(fj)
        si_cnt = len(true_bad)
    ms.set_selection_none()

    with open(out_stl, "rb") as f:
        f.read(80)
        n = struct.unpack("<I", f.read(4))[0]
        raw = f.read(n * 50)
    dt = np.dtype([("n", "<3f4"), ("v0", "<3f4"), ("v1", "<3f4"), ("v2", "<3f4"), ("attr", "<u2")])
    a = np.frombuffer(raw, dtype=dt)
    tris = np.stack([a["v0"], a["v1"], a["v2"]], axis=1).astype(np.float64)
    signed_vol = float(np.sum(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2]))) / 6.0)

    edges_dir: dict[tuple[int, int], list[int]] = {}
    for x, y, z in of:
        for u, w in ((int(x), int(y)), (int(y), int(z)), (int(z), int(x))):
            k = (u, w) if u < w else (w, u)
            d = 1 if u < w else -1
            edges_dir.setdefault(k, []).append(d)
    same_ori = sum(1 for ds in edges_dir.values() if len(ds) == 2 and ds[0] + ds[1] != 0)

    e0 = tris[:, 1] - tris[:, 0]
    e1 = tris[:, 2] - tris[:, 1]
    e2 = tris[:, 0] - tris[:, 2]
    l0 = np.linalg.norm(e0, axis=1)
    l1 = np.linalg.norm(e1, axis=1)
    l2 = np.linalg.norm(e2, axis=1)
    area = 0.5 * np.linalg.norm(np.cross(e0, -e2), axis=1)
    denom = np.maximum(l0 * l0 + l1 * l1 + l2 * l2, 1e-30)
    tri_q = (4.0 * np.sqrt(3.0) * area) / denom

    def ang(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        nu = np.maximum(np.linalg.norm(u, axis=1), 1e-30)
        nv = np.maximum(np.linalg.norm(v, axis=1), 1e-30)
        c = np.clip(np.einsum("ij,ij->i", u, v) / (nu * nv), -1.0, 1.0)
        return np.degrees(np.arccos(c))

    min_angs = np.minimum(np.minimum(ang(e0, -e2), ang(e1, -e0)), ang(e2, -e1))

    res: dict = {
        "judge_ok": True,
        "out_verts": out_v,
        "out_faces": out_f,
        "is_two_manifold": bool(topo.get("is_mesh_two_manifold", False)),
        "boundary_edges": int(topo.get("boundary_edges", -1)),
        "non_manifold_edges": int(topo.get("non_two_manifold_edges", -1)),
        "components": int(topo.get("connected_components_number", -1)),
        "self_intersect_faces": si_cnt,
        "pymeshlab_si_raw": si_raw,
        "same_ori_edges": int(same_ori),
        "signed_vol": round(signed_vol, 4),
        "mean_tri_q": round(float(tri_q.mean()), 4),
        "min_ang_deg": round(float(min_angs.min()), 4),
        "p05_min_ang_deg": round(float(np.percentile(min_angs, 5)), 2),
        "mean_min_ang_deg": round(float(min_angs.mean()), 2),
        "sliver_lt1_count": int((min_angs < 1.0).sum()),
        "sliver_lt5_pct": round(100.0 * float((min_angs < 5.0).mean()), 3),
    }

    if ref_path != "-" and os.path.exists(ref_path):
        ms.load_new_mesh(ref_path)
        ref_m = ms.mesh(1)
        diag = float(ref_m.bounding_box().diagonal())
        snum = min(40000, max(20000, out_f))
        r1 = ms.get_hausdorff_distance(sampledmesh=0, targetmesh=1, samplenum=snum)
        r2 = ms.get_hausdorff_distance(sampledmesh=1, targetmesh=0, samplenum=snum)
        res["diag"] = round(diag, 4)
        res["hd_o2r_pct"] = round(100.0 * float(r1["max"]) / diag, 3) if diag > 0 else None
        res["hd_r2o_pct"] = round(100.0 * float(r2["max"]) / diag, 3) if diag > 0 else None
        res["hd_rms_pct"] = round(100.0 * max(float(r1["RMS"]), float(r2["RMS"])) / diag, 3) if diag > 0 else None

    res["strict_pass"] = (
        res["out_faces"] > 0
        and res["is_two_manifold"] is True
        and res["boundary_edges"] == 0
        and res["non_manifold_edges"] == 0
        and res["self_intersect_faces"] == 0
        and res["same_ori_edges"] == 0
        and res["signed_vol"] > 0.0
    )

    if clean_obj != "-" and os.path.exists(clean_obj):
        ms_ref = pymeshlab.MeshSet()
        ms_ref.load_new_mesh(clean_obj)
        ms_ref.meshing_remove_duplicate_vertices()
        mr = ms_ref.current_mesh()
        rv, rf = np.asarray(mr.vertex_matrix(), dtype=np.float64), np.asarray(mr.face_matrix(), dtype=np.int32)
        ref_diag = float(mr.bounding_box().diagonal())

        ref_sharp = extract_sharp_edge_midpoints(rv, rf, 30.0)
        out_sharp = extract_sharp_edge_midpoints(ov, of, 30.0)
        if len(ref_sharp) > 0 and len(out_sharp) > 0:
            d_r2o, _ = cKDTree(out_sharp).query(ref_sharp)
            d_o2r, _ = cKDTree(ref_sharp).query(out_sharp)
            tol = 0.005 * ref_diag
            res["ref_sharp_edges"] = int(len(ref_sharp))
            res["out_sharp_edges"] = int(len(out_sharp))
            res["sharp_recall_pct"] = round(100.0 * float((d_r2o <= tol).mean()), 1)
            res["sharp_prec_pct"] = round(100.0 * float((d_o2r <= tol).mean()), 1)
            res["sharp_med_err_pct"] = round(100.0 * float(np.median(d_r2o)) / ref_diag, 4)

        if clean_fids_path != "-" and out_fids_path != "-" and os.path.exists(clean_fids_path) and os.path.exists(out_fids_path):
            clean_fids = np.loadtxt(clean_fids_path, dtype=np.int32)
            out_fids = np.loadtxt(out_fids_path, dtype=np.int32)
            dropped = set()
            if meta_path != "-" and os.path.exists(meta_path):
                with open(meta_path, encoding="utf-8") as mf:
                    dropped = set(json.load(mf).get("dropped_face_ids", []))

            cv_list, cf_list = [], []
            with open(clean_obj, encoding="utf-8") as f:
                for ln in f:
                    if ln.startswith("v "):
                        cv_list.append([float(x) for x in ln.split()[1:4]])
                    elif ln.startswith("f "):
                        cf_list.append([int(x.split("/")[0]) - 1 for x in ln.split()[1:4]])
            cv = np.asarray(cv_list, dtype=np.float64)
            cf = np.asarray(cf_list, dtype=np.int32)

            keep_mask = np.array([int(fid) not in dropped for fid in clean_fids], dtype=bool)
            cf_keep = cf[keep_mask]
            fids_keep = clean_fids[keep_mask]
            c_cent = cv[cf_keep].mean(axis=1)
            c_n = np.cross(cv[cf_keep[:, 1]] - cv[cf_keep[:, 0]], cv[cf_keep[:, 2]] - cv[cf_keep[:, 0]])
            c_nl = np.linalg.norm(c_n, axis=1, keepdims=True)
            c_n = np.divide(c_n, c_nl, out=np.zeros_like(c_n), where=c_nl > 1e-12)

            o_cent = ov[of].mean(axis=1)
            o_n = np.cross(ov[of[:, 1]] - ov[of[:, 0]], ov[of[:, 2]] - ov[of[:, 0]])
            o_nl = np.linalg.norm(o_n, axis=1, keepdims=True)
            o_n = np.divide(o_n, o_nl, out=np.zeros_like(o_n), where=o_nl > 1e-12)

            tree_c = cKDTree(c_cent)
            dists, idxs = tree_c.query(o_cent, k=min(8, len(c_cent)))
            if dists.ndim == 1:
                dists = dists[:, None]
                idxs = idxs[:, None]
            tol_p = 0.005 * ref_diag
            eval_cnt = 0
            match_cnt = 0
            for i in range(len(of)):
                if out_fids[i] >= 10000 or dists[i, 0] > tol_p:
                    continue
                best_j = 0
                best_score = -1.0
                for j in range(dists.shape[1]):
                    if dists[i, j] > tol_p:
                        break
                    nd = abs(float(np.dot(o_n[i], c_n[idxs[i, j]])))
                    if nd > best_score:
                        best_score = nd
                        best_j = j
                if best_score < 0.5:
                    continue
                eval_cnt += 1
                if int(out_fids[i]) == int(fids_keep[idxs[i, best_j]]):
                    match_cnt += 1

            res["patch_eval_tris"] = int(eval_cnt)
            res["patch_exact_acc_pct"] = round(100.0 * match_cnt / max(1, eval_cnt), 2)
            res["patch_baffle_leak"] = int((out_fids < 0).sum())
            res["patch_cap_tris"] = int((out_fids >= 10000).sum())

    return res


def judge_stl_subprocess(
    python_exe: str,
    out_stl: str,
    ref_path: str = "-",
    clean_obj: str = "-",
    clean_fids: str = "-",
    meta: str = "-",
    out_fids: str = "-",
    timeout: int = 120,
    env: dict | None = None,
) -> dict:
    cmd = [python_exe, os.path.abspath(__file__), out_stl, ref_path, clean_obj, clean_fids, meta, out_fids]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    if p.returncode != 0:
        return {"judge_ok": False, "strict_pass": False, "status_code": "judge_failed", "stderr": (p.stderr or p.stdout)[-240:]}
    for ln in reversed(p.stdout.strip().splitlines()):
        ln = ln.strip()
        if ln.startswith("{") and ln.endswith("}"):
            return json.loads(ln)
    return {"judge_ok": False, "strict_pass": False, "status_code": "no_json"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_stl")
    ap.add_argument("ref_path", nargs="?", default="-")
    ap.add_argument("clean_obj", nargs="?", default="-")
    ap.add_argument("clean_fids", nargs="?", default="-")
    ap.add_argument("meta", nargs="?", default="-")
    ap.add_argument("out_fids", nargs="?", default="-")
    cli_args = ap.parse_args()
    print(json.dumps(judge_stl_inproc(
        cli_args.out_stl,
        cli_args.ref_path,
        cli_args.clean_obj,
        cli_args.clean_fids,
        cli_args.meta,
        cli_args.out_fids,
    )))
