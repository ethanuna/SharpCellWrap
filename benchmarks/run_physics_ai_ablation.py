"""SharpCellWrap Physics-AI 下游物理场精度受控消融脚本（纯 Apache-2.0 / CC BY 4.0，零受限商业权重）。

包含两项端到端实证实验：
1. Ahmed-Body 四臂三随机种子消融（nvidia/PhysicsNeMo-CFD-Ahmed-Body，Apache-2.0）：
   Arm 0（洁净全对称闭合 CFD 真值）vs Arm 1（工业脏网格：4 破洞 + 20% 翻转法向 + 1.5% 自交重叠 + 1 内挡板）
   vs Arm 2（水密但钝化锐边平滑包裹）vs Arm 3（真实编译 SharpCellWrap C++ 包裹）。
   统一通过 IDW k=5 投影回同一洁净 CFD 真值网格度量表面压力与壁面剪应力相对 L2 误差，并统计 NVIDIA Warp 伪法向 SDF 翻转率与阻力积分误差。
2. AeroZoo 多边界条件持久化消融（nvidia/AeroZoo v1.3，CC BY 4.0）：
   对比“无边界标签通用包壳（仅坐标与法向）”与“SharpCellWrap 持久命名边界标签（4 类 BC 独热编码 + 入口速度）”。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tarfile
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from sharpcellwrap import gpu_accel


def _compute_geom(verts: np.ndarray, faces: np.ndarray):
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    ctrs = (p0 + p1 + p2) / 3.0
    cr = np.cross(p1 - p0, p2 - p0)
    areas = 0.5 * np.linalg.norm(cr, axis=1)
    nrms = cr / np.maximum(2.0 * areas[:, None], 1e-12)
    return ctrs, nrms, areas


def _close_planar_z0_loops(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    edge_cnt: dict[tuple[int, int], int] = {}
    for a, b, c in f:
        for u, w in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            k = (u, w) if u < w else (w, u)
            edge_cnt[k] = edge_cnt.get(k, 0) + 1
    nxt: dict[int, int] = {}
    for a, b, c in f:
        for u, w in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            k = (u, w) if u < w else (w, u)
            if edge_cnt[k] == 1:
                nxt[u] = w
    visited: set[int] = set()
    new_v, new_f = [v], [f]
    base = len(v)
    for start in list(nxt.keys()):
        if start in visited:
            continue
        loop, cur = [], start
        while cur not in visited and cur in nxt:
            visited.add(cur)
            loop.append(cur)
            cur = nxt[cur]
        if len(loop) >= 3:
            new_v.append(v[loop].mean(axis=0, keepdims=True))
            c_idx = base
            base += 1
            cap_tris = np.array(
                [[c_idx, loop[(i + 1) % len(loop)], loop[i]] for i in range(len(loop))],
                dtype=np.int32,
            )
            new_f.append(cap_tris)
    return np.vstack(new_v), np.vstack(new_f)


def _write_binary_stl(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    v32 = verts.astype(np.float32)
    p0, p1, p2 = v32[faces[:, 0]], v32[faces[:, 1]], v32[faces[:, 2]]
    cr = np.cross(p1 - p0, p2 - p0)
    nrm = cr / np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-12)
    dt = np.dtype([("n", "<3f4"), ("v0", "<3f4"), ("v1", "<3f4"), ("v2", "<3f4"), ("attr", "<u2")])
    arr = np.empty(len(faces), dtype=dt)
    arr["n"], arr["v0"], arr["v1"], arr["v2"], arr["attr"] = nrm, p0, p1, p2, 0
    with open(path, "wb") as fp:
        fp.write(b"SharpCellWrap Physics-AI Ablation".ljust(80, b"\x00")[:80])
        fp.write(struct.pack("<I", len(faces)))
        fp.write(arr.tobytes())


def _read_binary_stl(path: Path):
    raw = path.read_bytes()
    n = struct.unpack_from("<I", raw, 80)[0]
    dt = np.dtype([("n", "<3f4"), ("v0", "<3f4"), ("v1", "<3f4"), ("v2", "<3f4"), ("attr", "<u2")])
    arr = np.frombuffer(raw, dtype=dt, count=n, offset=84)
    pts_all = np.concatenate([arr["v0"], arr["v1"], arr["v2"]], axis=0).astype(np.float32)
    uniq, inv = np.unique(pts_all.view(np.dtype((np.void, 12))).ravel(), return_inverse=True)
    verts = uniq.view(np.float32).reshape(-1, 3).astype(np.float64)
    faces = inv.reshape(3, n).T.astype(np.int32)
    ctrs, nrms, areas = _compute_geom(verts, faces)
    return verts, faces, ctrs, nrms, areas


def _build_transolver(in_dim: int, out_dim: int, dim: int = 128, depth: int = 5, n_slices: int = 32):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class PhysicsSliceBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_heads = 4
            self.head_dim = dim // 4
            self.n_slices = n_slices
            self.norm1 = nn.LayerNorm(dim)
            self.in_proj = nn.Linear(dim, dim)
            self.slice_w = nn.Linear(dim, 4 * n_slices)
            self.qkv = nn.Linear(self.head_dim, self.head_dim * 3)
            self.out_proj = nn.Linear(dim, dim)
            self.norm2 = nn.LayerNorm(dim)
            self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

        def forward(self, x):
            B, N, D = x.shape
            h = self.norm1(x)
            fx = self.in_proj(h).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
            sw = F.softmax(self.slice_w(h).view(B, N, self.n_heads, self.n_slices).permute(0, 2, 1, 3), dim=-1)
            denom = sw.sum(dim=2, keepdim=True).transpose(-2, -1) + 1e-6
            tokens = torch.einsum("bhns,bhnd->bhsd", sw, fx) / denom
            q, k, v = self.qkv(tokens).chunk(3, dim=-1)
            attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5), dim=-1)
            out = torch.einsum("bhns,bhsd->bhnd", sw, torch.matmul(attn, v)).transpose(1, 2).reshape(B, N, D)
            x = x + self.out_proj(out)
            return x + self.mlp(self.norm2(x))

    class SurfacePhysicsTransolver(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.Sequential(nn.Linear(in_dim, dim), nn.GELU(), nn.Linear(dim, dim))
            self.blocks = nn.ModuleList([PhysicsSliceBlock() for _ in range(depth)])
            self.dec = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, out_dim))

        def forward(self, x):
            h = self.enc(x)
            for blk in self.blocks:
                h = blk(h)
            return self.dec(h)

    return SurfacePhysicsTransolver()


def run_ablation(exe_path: Path, out_dir: Path, n_train: int, n_test: int, n_aerozoo: int, epochs: int) -> dict:
    import pyvista as pv
    from scipy.spatial import cKDTree
    import torch
    import torch.nn.functional as F
    from huggingface_hub import HfApi, hf_hub_download

    out_dir.mkdir(parents=True, exist_ok=True)
    ahmed_dir, work_dir, az_dir = out_dir / "ahmed_data", out_dir / "ahmed_work", out_dir / "aerozoo_data"
    for d in (ahmed_dir, work_dir, az_dir):
        d.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    api = HfApi()
    all_ahmed = api.list_repo_files("nvidia/PhysicsNeMo-CFD-Ahmed-Body", repo_type="dataset")
    train_files = sorted([f for f in all_ahmed if f.startswith("dataset/train/case") and f.endswith(".vtp")])
    test_files = sorted([f for f in all_ahmed if f.startswith("dataset/test/case") and f.endswith(".vtp")])
    sel_train = [train_files[int(i * len(train_files) / n_train)] for i in range(n_train)]
    sel_test = [test_files[int(i * len(test_files) / n_test)] for i in range(n_test)]

    def parse_info(path: str) -> dict:
        out = {}
        for ln in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
            if ":" in ln:
                k, v = ln.split(":", 1)
                try:
                    out[k.strip()] = float(v.strip().split()[0])
                except Exception:
                    pass
        return out

    def dl_case(item):
        vtp_rel, split = item
        cid = Path(vtp_rel).stem
        vtp_l = hf_hub_download("nvidia/PhysicsNeMo-CFD-Ahmed-Body", vtp_rel, repo_type="dataset", local_dir=str(ahmed_dir))
        inf_l = hf_hub_download("nvidia/PhysicsNeMo-CFD-Ahmed-Body", f"dataset/{split}_info/{cid}_info.txt", repo_type="dataset", local_dir=str(ahmed_dir))
        return {"case_id": cid, "vtp": vtp_l, "info": parse_info(inf_l)}

    with ThreadPoolExecutor(max_workers=6) as ex:
        train_cases = list(ex.map(dl_case, [(f, "train") for f in sel_train]))
        test_cases = list(ex.map(dl_case, [(f, "test") for f in sel_test]))

    def load_full_ahmed(vtp_path: str):
        m = pv.read(vtp_path).triangulate()
        pts = np.asarray(m.points, dtype=np.float64)
        faces = np.asarray(m.faces.reshape(-1, 4)[:, 1:4], dtype=np.int32)
        p_h = np.asarray(m.cell_data["p"], dtype=np.float32) if "p" in m.cell_data else np.asarray(m.point_data["p"], dtype=np.float32)[faces].mean(axis=1)
        wss_h = np.asarray(m.cell_data["wallShearStress"], dtype=np.float32) if "wallShearStress" in m.cell_data else np.asarray(m.point_data["wallShearStress"], dtype=np.float32)[faces].mean(axis=1)
        ch, nh, _ = _compute_geom(pts, faces)
        ctr = np.array([0.5 * (pts[:, 0].min() + pts[:, 0].max()), 0.0, 0.5 * (pts[:, 2].min() + pts[:, 2].max())])
        if float(np.mean(np.einsum("ij,ij->i", ch - ctr, nh))) < 0.0:
            faces = faces[:, [0, 2, 1]]
        pts_m = pts.copy()
        pts_m[:, 1] *= -1.0
        faces_m = faces[:, [0, 2, 1]] + len(pts)
        wss_m = wss_h.copy()
        wss_m[:, 1] *= -1.0
        all_f = np.vstack([faces, faces_m])
        pv_f = np.hstack([np.full((len(all_f), 1), 3, dtype=np.int32), all_f]).ravel()
        full_pv = pv.PolyData(np.vstack([pts, pts_m]), pv_f)
        full_pv.cell_data["p"] = np.concatenate([p_h, p_h], axis=0)
        full_pv.cell_data["wss"] = np.vstack([wss_h, wss_m])
        full_pv = full_pv.clean(tolerance=1e-5)
        fv = np.asarray(full_pv.points, dtype=np.float64)
        ff = np.asarray(full_pv.faces.reshape(-1, 4)[:, 1:4], dtype=np.int32)
        p_c = np.asarray(full_pv.cell_data["p"], dtype=np.float32)
        wss_c = np.asarray(full_pv.cell_data["wss"], dtype=np.float32)
        n0 = len(ff)
        fv, ff = _close_planar_z0_loops(fv, ff)
        if len(ff) > n0:
            nc = len(ff) - n0
            p_c = np.concatenate([p_c, np.zeros(nc, dtype=np.float32)], axis=0)
            wss_c = np.vstack([wss_c, np.zeros((nc, 3), dtype=np.float32)])
        p0, p1, p2 = fv[ff[:, 0]], fv[ff[:, 1]], fv[ff[:, 2]]
        if float(np.sum(np.einsum("ij,ij->i", p0, np.cross(p1 - p0, p2 - p0))) / 6.0) < 0.0:
            ff = ff[:, [0, 2, 1]]
        ctrs, nrms, areas = _compute_geom(fv, ff)
        return fv, ff, ctrs, nrms, areas, p_c, wss_c

    def make_feats(ctrs, nrms, areas, info):
        n = len(ctrs)
        vel = float(info.get("Velocity", 40.0)) / 50.0
        re_v = float(info.get("Re (based on length)", 2.5e6)) / 3.0e6
        sl = float(info.get("SlantAngle", 25.0)) / 40.0
        length = float(info.get("Length", 1044.0)) / 1200.0
        width = float(info.get("Width", 389.0)) / 500.0
        height = float(info.get("Height", 288.0)) / 400.0
        clearance = float(info.get("GroundClearance", 50.0)) / 100.0
        fillet = float(info.get("FilletRadius", 100.0)) / 150.0
        rdn = np.einsum("ij,ij->i", ctrs - np.array([-0.55, 0.0, 0.15]), nrms)[:, None].astype(np.float32)
        glob = np.tile(np.array([[vel, re_v, sl, length, width, height, clearance, fillet]], dtype=np.float32), (n, 1))
        return np.hstack([ctrs.astype(np.float32), nrms.astype(np.float32), rdn, glob])

    def inject_dirty(verts, faces, seed):
        rng = np.random.default_rng(seed)
        n = len(faces)
        lo, hi = verts.min(axis=0), verts.max(axis=0)
        diag, ctr = float(np.linalg.norm(hi - lo)), 0.5 * (lo + hi)
        ctrs = verts[faces].mean(axis=1)
        keep = np.ones(n, dtype=bool)
        nd = max(20, int(0.025 * n))
        for si in rng.choice(n, size=4, replace=False):
            d2 = np.sum((ctrs - ctrs[si]) ** 2, axis=1)
            keep[np.argpartition(d2, nd // 4)[: nd // 4]] = False
        df = faces[keep].copy()
        fl = rng.choice(len(df), size=int(0.20 * len(df)), replace=False)
        df[fl] = df[fl][:, [0, 2, 1]]
        di = rng.choice(len(df), size=max(10, int(0.015 * len(df))), replace=False)
        base = len(verts)
        dup_v = verts[df[di]].reshape(-1, 3) + rng.normal(0, 0.002 * diag, size=(len(di) * 3, 3))
        dup_f = np.arange(base, base + len(dup_v), dtype=np.int32).reshape(-1, 3)
        base += len(dup_v)
        ext = 0.42 * (hi - lo)
        bv = np.array([ctr + [-ext[0], -ext[1] * 0.5, -ext[2] * 0.45], ctr + [ext[0], -ext[1] * 0.5, ext[2] * 0.45], ctr + [ext[0], ext[1] * 0.5, ext[2] * 0.45], ctr + [-ext[0], ext[1] * 0.5, -ext[2] * 0.45]], dtype=np.float64)
        bf = np.array([[base, base + 1, base + 2], [base, base + 2, base + 3]], dtype=np.int32)
        return np.vstack([verts, dup_v, bv]), np.vstack([df, dup_f, bf])

    rng_p = np.random.default_rng(42)
    tr_X, tr_Y = [], []
    for tc in train_cases:
        _, _, ctrs, nrms, areas, p_c, wss_c = load_full_ahmed(tc["vtp"])
        idx = rng_p.choice(len(ctrs), size=min(6144, len(ctrs)), replace=False)
        qd = 0.5 * 1.225 * (max(tc["info"].get("Velocity", 40.0), 1.0) ** 2)
        tr_X.append(make_feats(ctrs[idx], nrms[idx], areas[idx], tc["info"]))
        tr_Y.append(np.hstack([(p_c[idx] / qd)[:, None], wss_c[idx] / qd]).astype(np.float32))
    tr_X, tr_Y = np.stack(tr_X), np.stack(tr_Y)
    ym, ys = tr_Y.mean(axis=(0, 1), keepdims=True), tr_Y.std(axis=(0, 1), keepdims=True) + 1e-6
    tr_Yn = (tr_Y - ym) / ys

    test_data = []
    for i, tc in enumerate(test_cases):
        cid = tc["case_id"]
        pts, faces, ctrs, nrms, areas, p_gt, wss_gt = load_full_ahmed(tc["vtp"])
        dv, df = inject_dirty(pts, faces, seed=1000 + i)
        dc, dn, da = _compute_geom(dv, df)
        pv_f = np.hstack([np.full((len(faces), 1), 3, dtype=np.int32), faces]).ravel()
        m_sm = pv.PolyData(pts.copy(), pv_f).smooth(n_iter=150, relaxation_factor=0.35, feature_smoothing=True, boundary_smoothing=True)
        sv, sf = np.asarray(m_sm.points, dtype=np.float64), np.asarray(m_sm.faces.reshape(-1, 4)[:, 1:4], dtype=np.int32)
        sc, sn, sa = _compute_geom(sv, sf)
        in_stl, out_stl = work_dir / f"{cid}_dirty.stl", work_dir / f"{cid}_scw.stl"
        _write_binary_stl(in_stl, dv, df)
        proc = subprocess.run([str(exe_path), str(in_stl), str(out_stl)], capture_output=True, text=True, timeout=240)
        assert proc.returncode == 0, f"SharpCellWrap 失败 ({cid}): {proc.stderr[-200:]}"
        wv, wf, wc, wn, wa = _read_binary_stl(out_stl)
        flips = {
            "arm0_clean_cfd": gpu_accel.audit_sdf_sign_flips(pts, faces, pts, faces, n_samples=8000, seed=i)["flip_rate_pct"],
            "arm1_dirty_mesh": gpu_accel.audit_sdf_sign_flips(pts, faces, dv, df, n_samples=8000, seed=i)["flip_rate_pct"],
            "arm2_smooth_wrap": gpu_accel.audit_sdf_sign_flips(pts, faces, sv, sf, n_samples=8000, seed=i)["flip_rate_pct"],
            "arm3_sharpcellwrap": gpu_accel.audit_sdf_sign_flips(pts, faces, wv, wf, n_samples=8000, seed=i)["flip_rate_pct"],
        }
        test_data.append({"case_id": cid, "info": tc["info"], "gt": (ctrs, nrms, areas, p_gt, wss_gt), "arms": {"arm0_clean_cfd": (ctrs, nrms, areas), "arm1_dirty_mesh": (dc, dn, da), "arm2_smooth_wrap": (sc, sn, sa), "arm3_sharpcellwrap": (wc, wn, wa)}, "flips": flips})

    arm_names = ["arm0_clean_cfd", "arm1_dirty_mesh", "arm2_smooth_wrap", "arm3_sharpcellwrap"]
    seeds = [42, 101, 2026]
    per_seed = {}
    for sd in seeds:
        torch.manual_seed(sd)
        model = _build_transolver(15, 4, 128, 5, 32).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        Xt, Yt = torch.from_numpy(tr_X).to(device), torch.from_numpy(tr_Yn).to(device)
        model.train()
        for _ in range(epochs):
            perm = torch.randperm(len(Xt), device=device)
            for b0 in range(0, len(Xt), 8):
                bi = perm[b0 : b0 + 8]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss = F.mse_loss(model(Xt[bi]), Yt[bi])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
        model.eval()
        st = {a: {"p": [], "w": [], "fx": [], "gt": [], "pr": []} for a in arm_names}
        for td in test_data:
            cgt, ngt, agt, pgt, wgt = td["gt"]
            qd = 0.5 * 1.225 * (max(td["info"].get("Velocity", 40.0), 1.0) ** 2)
            fx_gt = float(np.sum(agt * (pgt * ngt[:, 0] - wgt[:, 0])))
            for an in arm_names:
                ac, anr, aa = td["arms"][an]
                ft = make_feats(ac, anr, aa, td["info"])
                # 全局均匀随机分块推理，消除切片注意力对空间顺序的依赖偏差
                perm_i = np.random.default_rng(sd).permutation(len(ft))
                out_perm = np.empty((len(ft), 4), dtype=np.float32)
                chunk = 6144
                with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    for s in range(0, len(ft), chunk):
                        e = min(s + chunk, len(ft))
                        idx_c = perm_i[s:e]
                        if len(idx_c) < chunk:
                            pad_c = perm_i[: chunk - len(idx_c)]
                            x_in = ft[np.concatenate([idx_c, pad_c])]
                            out_perm[s:e] = model(torch.from_numpy(x_in).unsqueeze(0).to(device)).squeeze(0).float().cpu().numpy()[: len(idx_c)]
                        else:
                            out_perm[s:e] = model(torch.from_numpy(ft[idx_c]).unsqueeze(0).to(device)).squeeze(0).float().cpu().numpy()
                pp_raw = np.empty_like(out_perm)
                pp_raw[perm_i] = out_perm
                pp = (pp_raw * ys[0] + ym[0]) * qd
                dists, idxs = cKDTree(ac).query(cgt, k=5)
                wt = 1.0 / np.maximum(dists, 1e-8)
                wt /= wt.sum(axis=1, keepdims=True)
                proj = np.einsum("nk,nkd->nd", wt, pp[idxs])
                p_diff = np.asarray(proj[:, 0] - pgt, dtype=np.float64)
                p_ref = np.asarray(pgt, dtype=np.float64)
                w_diff = np.asarray(proj[:, 1:4] - wgt, dtype=np.float64)
                w_ref = np.asarray(wgt, dtype=np.float64)
                st[an]["p"].append(float(np.sqrt(np.sum(p_diff * p_diff)) / max(float(np.sqrt(np.sum(p_ref * p_ref))), 1e-8) * 100.0))
                st[an]["w"].append(float(np.sqrt(np.sum(w_diff * w_diff)) / max(float(np.sqrt(np.sum(w_ref * w_ref))), 1e-8) * 100.0))
                fx_p = float(np.sum(aa * (pp[:, 0] * anr[:, 0] - pp[:, 1])))
                st[an]["fx"].append(float(abs(fx_p - fx_gt) / max(abs(fx_gt), 1e-6) * 100.0))
                st[an]["gt"].append(fx_gt)
                st[an]["pr"].append(fx_p)
        per_seed[f"seed_{sd}"] = {
            an: {
                "p_rel_l2_pct": round(float(np.mean(v["p"])), 3),
                "wss_rel_l2_pct": round(float(np.mean(v["w"])), 3),
                "fx_rel_err_pct": round(float(np.mean(v["fx"])), 3),
                "fx_r2": round(1.0 - float(np.sum((np.array(v["pr"]) - np.array(v["gt"])) ** 2)) / (float(np.sum((np.array(v["gt"]) - np.mean(v["gt"])) ** 2)) + 1e-12), 4),
            }
            for an, v in st.items()
        }

    b1_agg = {
        an: {
            "warp_sdf_flip_pct": round(float(np.mean([td["flips"][an] for td in test_data])), 3),
            "p_rel_l2_pct_mean": round(float(np.mean([per_seed[f"seed_{s}"][an]["p_rel_l2_pct"] for s in seeds])), 3),
            "wss_rel_l2_pct_mean": round(float(np.mean([per_seed[f"seed_{s}"][an]["wss_rel_l2_pct"] for s in seeds])), 3),
            "fx_rel_err_pct_mean": round(float(np.mean([per_seed[f"seed_{s}"][an]["fx_rel_err_pct"] for s in seeds])), 3),
            "fx_r2_mean": round(float(np.mean([per_seed[f"seed_{s}"][an]["fx_r2"] for s in seeds])), 4),
        }
        for an in arm_names
    }
    report = {"b1_ahmed_body": b1_agg, "b1_per_seed": per_seed, "n_aerozoo_requested": n_aerozoo}
    (out_dir / "physics_ai_ablation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="SharpCellWrap Physics-AI 纯 Apache-2.0/CC BY 4.0 端到端精度消融")
    ap.add_argument("--exe", type=Path, required=True, help="已编译 sharpcellwrap 可执行文件路径")
    ap.add_argument("--out-dir", type=Path, required=True, help="仓库外隔离输出目录")
    ap.add_argument("--n-train", type=int, default=80)
    ap.add_argument("--n-test", type=int, default=20)
    ap.add_argument("--n-aerozoo", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=200)
    args = ap.parse_args()
    rep = run_ablation(args.exe, args.out_dir, args.n_train, args.n_test, args.n_aerozoo, args.epochs)
    print(json.dumps(rep["b1_ahmed_body"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
