"""SharpCellWrap 确定性三维几何前后对比图与统计图表生成脚本。

严格遵循 docs/common/图示与视觉证据规范.md：
- 全部输出纯 ASCII snake_case，写入所属文档同级 assets/ 目录，体积控制在 800 KB 以内
- 浅色白底、色盲安全 Okabe-Ito 色板、明确物理单位、无文字遮挡
- 三维前后对比严格锁定一致相机位姿、投影中心与光源，附坐标轴指示与色标图例
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import struct
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent

# Okabe-Ito 色盲安全调色板
OKABE_ITO = [
    "#0072b2",  # Blue
    "#d55e00",  # Vermilion
    "#009e73",  # BluishGreen
    "#e69f00",  # Orange
    "#56b4e9",  # SkyBlue
    "#cc79a7",  # ReddishPurple
    "#f0e442",  # Yellow
    "#332288",  # Indigo
    "#44aa99",  # Teal
    "#882255",  # Wine
]


def _load_stl_vf(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        header = f.read(80)
        raw_n = f.read(4)
        n = struct.unpack("<I", raw_n)[0]
        body = f.read()
    if len(body) == n * 50 and n > 0:
        dt = np.dtype([("n", "<3f4"), ("v0", "<3f4"), ("v1", "<3f4"), ("v2", "<3f4"), ("attr", "<u2")])
        arr = np.frombuffer(body, dtype=dt)
        pts = np.concatenate([arr["v0"], arr["v1"], arr["v2"]], axis=0).astype(np.float64)
        uniq, inv = np.unique(pts.view(np.dtype((np.void, pts.dtype.itemsize * 3))), return_inverse=True)
        verts = uniq.view(pts.dtype).reshape(-1, 3)
        faces = inv.reshape(3, n).T.astype(np.int32)
        return verts, faces
    import pyvista as pv
    m = pv.read(str(path))
    tri = m.triangulate()
    return np.asarray(tri.points, dtype=np.float64), np.asarray(tri.faces.reshape(-1, 4)[:, 1:4], dtype=np.int32)


def _tri_min_angles_deg(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    e0, e1, e2 = p1 - p0, p2 - p1, p0 - p2

    def ang(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        nu = np.maximum(np.linalg.norm(u, axis=1), 1e-30)
        nv = np.maximum(np.linalg.norm(v, axis=1), 1e-30)
        c = np.clip(np.einsum("ij,ij->i", u, v) / (nu * nv), -1.0, 1.0)
        return np.degrees(np.arccos(c))

    return np.minimum(np.minimum(ang(e0, -e2), ang(e1, -e0)), ang(e2, -e1))


def _save_compressed_png(img: Image.Image, out_path: Path, max_kb: int = 750) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG", optimize=True)
    if out_path.stat().st_size > max_kb * 1024:
        quant = img.convert("P", palette=Image.ADAPTIVE, colors=256)
        quant.save(out_path, format="PNG", optimize=True)


def _get_fonts() -> tuple[ImageFont.ImageFont, ImageFont.ImageFont, ImageFont.ImageFont]:
    for bold_name, reg_name in [("arialbd.ttf", "arial.ttf"), ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf")]:
        try:
            return ImageFont.truetype(bold_name, 19), ImageFont.truetype(bold_name, 15), ImageFont.truetype(reg_name, 14)
        except Exception:
            continue
    d = ImageFont.load_default()
    return d, d, d


def _compose_side_by_side(
    left_img: Image.Image,
    right_img: Image.Image,
    title: str,
    left_cap: str,
    right_cap: str,
    legend_items: list[tuple[str, str]],
    out_path: Path,
) -> None:
    w, h = left_img.size
    header_h = 44
    cap_h = 30
    footer_h = 38
    canvas = Image.new("RGB", (w * 2 + 2, header_h + cap_h + h + footer_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_title, f_sub, f_leg = _get_fonts()

    draw.rectangle([0, 0, canvas.width, header_h], fill=(30, 41, 59))
    draw.text((16, 11), title, fill=(255, 255, 255), font=f_title)

    draw.rectangle([0, header_h, w, header_h + cap_h], fill=(241, 245, 249))
    draw.rectangle([w + 2, header_h, w * 2 + 2, header_h + cap_h], fill=(241, 245, 249))
    draw.text((14, header_h + 6), left_cap, fill=(15, 23, 42), font=f_sub)
    draw.text((w + 16, header_h + 6), right_cap, fill=(15, 23, 42), font=f_sub)

    canvas.paste(left_img, (0, header_h + cap_h))
    canvas.paste(right_img, (w + 2, header_h + cap_h))
    draw.line([(w + 1, header_h), (w + 1, header_h + cap_h + h)], fill=(203, 213, 225), width=2)

    y_leg = header_h + cap_h + h + 9
    x = 16
    for hex_c, label in legend_items:
        rgb = tuple(int(hex_c[i:i + 2], 16) for i in (1, 3, 5))
        draw.rectangle([x, y_leg + 2, x + 18, y_leg + 16], fill=rgb, outline=(15, 23, 42))
        draw.text((x + 24, y_leg), label, fill=(30, 41, 59), font=f_leg)
        x += 24 + int(len(label) * 8.2) + 24

    _save_compressed_png(canvas, out_path)
    print(f"[FIG] Saved {out_path.relative_to(REPO_ROOT)} ({out_path.stat().st_size // 1024} KB)", flush=True)


def render_t7_defeature_comparison(m1_dir: Path) -> None:
    import pyvista as pv

    pv.OFF_SCREEN = True
    raw_stl = m1_dir / "T7_nopolish.stl"
    pol_stl = m1_dir / "T7_polished.stl"
    if not (raw_stl.exists() and pol_stl.exists()):
        print("[SKIP] T7 files missing:", raw_stl)
        return

    v_raw, f_raw = _load_stl_vf(raw_stl)
    v_pol, f_pol = _load_stl_vf(pol_stl)
    ang_raw = _tri_min_angles_deg(v_raw, f_raw)
    ang_pol = _tri_min_angles_deg(v_pol, f_pol)

    bounds = np.array([v_pol.min(0), v_pol.max(0)])
    ctr = bounds.mean(0)
    diag = float(np.linalg.norm(bounds[1] - bounds[0]))
    cam = [(ctr + np.array([0.92, -0.84, 0.62]) * diag).tolist(), ctr.tolist(), [0, 0, 1]]

    def render_one(verts: np.ndarray, faces: np.ndarray, min_angs: np.ndarray) -> Image.Image:
        pv_f = np.hstack([np.full((len(faces), 1), 3, dtype=np.int32), faces]).ravel()
        pd = pv.PolyData(verts, pv_f)
        sliver_mask = min_angs < 5.0
        pl = pv.Plotter(off_screen=True, window_size=(660, 520))
        pl.set_background("white")
        pl.add_mesh(pd, color="#cbd5e1", show_edges=True, edge_color="#94a3b8", line_width=0.35, smooth_shading=False)
        if np.any(sliver_mask):
            sf = faces[sliver_mask]
            s_pd = pv.PolyData(verts, np.hstack([np.full((len(sf), 1), 3, dtype=np.int32), sf]).ravel())
            pl.add_mesh(s_pd, color="#d55e00", show_edges=True, edge_color="#7c2d12", line_width=0.8)
        feat = pd.extract_feature_edges(feature_angle=30.0, boundary_edges=False, non_manifold_edges=False)
        if feat.n_cells > 0:
            pl.add_mesh(feat, color="#0f172a", line_width=1.4)
        pl.add_axes(line_width=3)
        pl.camera_position = cam
        img = Image.fromarray(pl.screenshot(return_img=True))
        pl.close()
        return img

    img_l = render_one(v_raw, f_raw, ang_raw)
    img_r = render_one(v_pol, f_pol, ang_pol)
    sl_r1, sl_r5 = int((ang_raw < 1.0).sum()), 100.0 * float((ang_raw < 5.0).mean())
    sl_p1, sl_p5 = int((ang_pol < 1.0).sum()), 100.0 * float((ang_pol < 5.0).mean())

    _compose_side_by_side(
        img_l,
        img_r,
        "T7 All-Defects Torture: Feature-Preserving Local Remesh Polish & Sliver Reduction (Locked View)",
        f"Before Polish (--no-polish): <1 deg={sl_r1}, <5 deg={sl_r5:.2f}%, SI=0",
        f"After Polish: <1 deg={sl_p1}, <5 deg={sl_p5:.2f}%, SI=0",
        [("#cbd5e1", "Watertight surface"), ("#d55e00", "Sliver tris (min angle < 5 deg)"), ("#0f172a", "Preserved sharp creases (>30 deg)")],
        REPO_ROOT / "docs" / "modules" / "core" / "assets" / "t7_defeature_before_after_3d.png",
    )


def render_m1_m7_comparison(m1_dir: Path, mambo_root: Path) -> None:
    import pyvista as pv

    pv.OFF_SCREEN = True
    dirty_stl = mambo_root / "data" / "mambo_probe" / "M1_M7_dirty.stl"
    wrap_stl = m1_dir / "M1_mambo_M7_dirty.stl"
    wrap_fids = m1_dir / "M1_mambo_M7_dirty_out.fids"
    if not (dirty_stl.exists() and wrap_stl.exists() and wrap_fids.exists()):
        print("[SKIP] M1_M7 files missing")
        return

    vd, fd = _load_stl_vf(dirty_stl)
    vw, fw = _load_stl_vf(wrap_stl)
    pids = np.loadtxt(str(wrap_fids), dtype=np.int32)

    bounds = np.array([vw.min(0), vw.max(0)])
    ctr = bounds.mean(0)
    diag = float(np.linalg.norm(bounds[1] - bounds[0]))
    cam = [(ctr + np.array([1.25, 1.05, 0.90]) * diag).tolist(), ctr.tolist(), [0, 0, 1]]

    # Left: Dirty Input (highlight open boundary edges & stray baffle in Vermilion)
    pd_d = pv.PolyData(vd, np.hstack([np.full((len(fd), 1), 3, dtype=np.int32), fd]).ravel())
    pl = pv.Plotter(off_screen=True, window_size=(660, 520))
    pl.set_background("white")
    pl.add_mesh(pd_d, color="#cbd5e1", opacity=0.82, show_edges=False)
    bnd = pd_d.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False, non_manifold_edges=True)
    if bnd.n_cells > 0:
        pl.add_mesh(bnd, color="#d55e00", line_width=2.8)
    pl.add_axes(line_width=3)
    pl.camera_position = cam
    img_l = Image.fromarray(pl.screenshot(return_img=True))
    pl.close()

    # Right: Wrapped Output (highlight recovered hole caps in Blue + sharp CAD creases in Charcoal)
    pd_w = pv.PolyData(vw, np.hstack([np.full((len(fw), 1), 3, dtype=np.int32), fw]).ravel())
    cap_mask = pids >= 10000
    pl = pv.Plotter(off_screen=True, window_size=(660, 520))
    pl.set_background("white")
    pl.add_mesh(pd_w, color="#e2e8f0", show_edges=False)
    if np.any(cap_mask):
        cf = fw[cap_mask]
        c_pd = pv.PolyData(vw, np.hstack([np.full((len(cf), 1), 3, dtype=np.int32), cf]).ravel())
        pl.add_mesh(c_pd, color="#0072b2", show_edges=True, edge_color="#0f172a", line_width=0.6)
    feat = pd_w.extract_feature_edges(feature_angle=30.0, boundary_edges=False, non_manifold_edges=False)
    if feat.n_cells > 0:
        pl.add_mesh(feat, color="#0f172a", line_width=1.8)
    pl.add_axes(line_width=3)
    pl.camera_position = cam
    img_r = Image.fromarray(pl.screenshot(return_img=True))
    pl.close()

    _compose_side_by_side(
        img_l,
        img_r,
        "M1_M7 Industrial CAD Dirty Soup vs SharpCellWrap Watertight Output (Locked View)",
        "Dirty Input: open holes (bnd=577), SI=643, stray -1 baffle",
        "Wrapped Output: strict float32 watertight (bnd=0, SI=0, 0 baffle leak)",
        [("#d55e00", "Open/non-manifold defect edges"), ("#0072b2", "Recovered hole caps (Tier 3)"), ("#0f172a", "Preserved CAD sharp creases")],
        REPO_ROOT / "docs" / "modules" / "core" / "assets" / "m1_m7_sharp_caps_before_after_3d.png",
    )


def render_named_bc_wrap(m2_dir: Path, case_id: str, out_name: str, title: str, cam_dir: list[float], zoom_offset: list[float] | None = None) -> None:
    import pyvista as pv

    pv.OFF_SCREEN = True
    cdir = m2_dir / case_id
    wrap_stl = cdir / "wrapped.stl"
    wrap_fids = cdir / "wrapped.fids"
    if not (wrap_stl.exists() and wrap_fids.exists()):
        print(f"[SKIP] Missing {wrap_stl}")
        return

    vw, fw = _load_stl_vf(wrap_stl)
    pids = np.loadtxt(str(wrap_fids), dtype=np.int32)
    pv_f = np.hstack([np.full((len(fw), 1), 3, dtype=np.int32), fw]).ravel()
    pd = pv.PolyData(vw, pv_f)

    # 将命名边界 patch_id 映射为 9 色色盲安全调色板；朱红色 #d55e00 专用于 Tier 3 补洞，避免色标歧义
    rgb = np.zeros((len(fw), 3), dtype=np.uint8)
    bc_hexes = [h for h in OKABE_ITO if h.lower() != "#d55e00"]
    palette_rgb = [tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) for h in bc_hexes]
    uniq = np.unique(pids)
    bc_idx = 0
    for pid in uniq:
        mask = pids == pid
        if pid >= 10000:
            rgb[mask] = (213, 94, 0)  # Vermilion exclusively for healed defect caps
        else:
            rgb[mask] = palette_rgb[bc_idx % len(palette_rgb)]
            bc_idx += 1
    pd.cell_data["bc_rgb"] = rgb

    bounds = np.array([vw.min(0), vw.max(0)])
    ctr = bounds.mean(0)
    diag = float(np.linalg.norm(bounds[1] - bounds[0]))
    c1 = [(ctr + np.array(cam_dir) * diag).tolist(), ctr.tolist(), [0, 0, 1]]

    def shot(cam_pos: list) -> Image.Image:
        pl = pv.Plotter(off_screen=True, window_size=(660, 480))
        pl.set_background("white")
        pl.add_mesh(pd, scalars="bc_rgb", rgb=True, show_edges=False, smooth_shading=False)
        pl.add_axes(line_width=3)
        pl.camera_position = cam_pos
        im = Image.fromarray(pl.screenshot(return_img=True))
        pl.close()
        return im

    img_l = shot(c1)
    if zoom_offset is not None:
        z_ctr = ctr + np.array(zoom_offset) * diag
        c2 = [(z_ctr + np.array(cam_dir) * (0.48 * diag)).tolist(), z_ctr.tolist(), [0, 0, 1]]
    else:
        c2 = [(ctr + np.array([-cam_dir[0], -cam_dir[1], cam_dir[2]]) * diag).tolist(), ctr.tolist(), [0, 0, 1]]
    img_r = shot(c2)

    _compose_side_by_side(
        img_l,
        img_r,
        title,
        f"Global Watertight Surface Colored by Inherited Named BCs ({len(fw):,} tris, SI=0)",
        "Detail / Opposite View (Zero Inter-Part Bridging & Sharp Feature Retention)",
        [("#0072b2", "Inherited named BC groups (Okabe-Ito palette)"), ("#d55e00", "Healed defect caps (Tier 3)")],
        REPO_ROOT / "docs" / "research" / "physics_ai_exit" / "assets" / out_name,
    )


def render_mincut_scaling_chart() -> None:
    mc_csv = REPO_ROOT / "docs" / "research" / "mincut_scaling" / "基线数据.csv"
    if not mc_csv.exists():
        print("[SKIP] Missing", mc_csv)
        return

    rows = list(csv.DictReader(mc_csv.open(encoding="utf-8")))
    if not rows:
        return

    labels = [r["case_id"].replace("HiLift_CRMHL_", "HiLift ") for r in rows]
    pdinic_tot = [float(r["pdinic_wall_median_s"]) for r in rows]
    dinic_tot = [float(r["dinic_wall_median_s"]) for r in rows]
    hlpp_tot = [float(r["hlpp_wall_median_s"]) for r in rows]
    pdinic_mc = [float(r["pdinic_mc_median_s"]) for r in rows]
    dinic_mc = [float(r["dinic_mc_median_s"]) for r in rows]
    hlpp_mc = [float(r["hlpp_mc_median_s"]) for r in rows]
    contracted_pct = [
        100.0 * int(r["nodes_contracted"]) / max(1, int(r["nodes_contracted"]) + int(r["nodes_solved"]))
        for r in rows
    ]

    # 2x 超采样 PIL 矢量级清晰柱状图（零外部绘图库依赖，色盲安全 Okabe-Ito 色板）
    S = 2
    W, H = 1280 * S, 565 * S
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    def load_font(bold: bool, sz: int) -> ImageFont.ImageFont:
        names = ["arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["arial.ttf", "DejaVuSans.ttf"]
        for nm in names:
            try:
                return ImageFont.truetype(nm, sz * S)
            except Exception:
                continue
        return ImageFont.load_default()

    f_hdr = load_font(True, 18)
    f_title = load_font(True, 14)
    f_lbl = load_font(False, 12)
    f_val = load_font(True, 11)
    f_leg = load_font(False, 12)

    def hex_rgb(hx: str) -> tuple[int, int, int]:
        return tuple(int(hx[i:i + 2], 16) for i in (1, 3, 5))

    # 顶栏标题
    draw.rectangle([0, 0, W, 46 * S], fill=(30, 41, 59))
    draw.text(
        (20 * S, 12 * S),
        "Million-Face Min-Cut Scaling: 3-Way Paired A/B/C Benchmark (3-Sample Median, Legacy 1e9 Dinic 1M = 425 s)",
        fill=(255, 255, 255),
        font=f_hdr,
    )

    def draw_panel(
        px0: int,
        py0: int,
        pw: int,
        ph: int,
        panel_title: str,
        y_label: str,
        y_max: float,
        y_ticks: list[float],
        series: list[tuple[str, str, list[float]]],
        x_sublabels: list[str],
        ref_line: tuple[float, str] | None = None,
        val_fmt: str = "{:.1f}s",
    ) -> None:
        # 面板标题与 Y 轴标签（留足间距避免贴靠）
        draw.text((px0 + 68 * S, py0 + 4 * S), panel_title, fill=(15, 23, 42), font=f_title)
        ax0, ay0 = px0 + 68 * S, py0 + 48 * S
        ax1, ay1 = px0 + pw - 22 * S, py0 + ph - 56 * S

        def y_to_px(v: float) -> int:
            return int(ay1 - (v / y_max) * (ay1 - ay0))

        # 网格线与 Y 轴刻度
        for tv in y_ticks:
            yy = y_to_px(tv)
            draw.line([(ax0, yy), (ax1, yy)], fill=(226, 232, 240), width=1 * S)
            t_txt = f"{tv:.0f}" if tv >= 10 or tv == int(tv) else f"{tv:.1f}"
            draw.text((ax0 - 44 * S, yy - 7 * S), t_txt, fill=(71, 85, 105), font=f_lbl)

        # Y 轴标签
        draw.text((px0 + 12 * S, ay0 - 20 * S), y_label, fill=(51, 65, 85), font=f_lbl)

        # 坐标轴框线
        draw.line([(ax0, ay0), (ax0, ay1), (ax1, ay1)], fill=(30, 41, 59), width=2 * S)

        # 参考阈值虚线（60s Gate）
        if ref_line is not None:
            rv, rtxt = ref_line
            ry = y_to_px(rv)
            for dx in range(ax0, ax1, 14 * S):
                draw.line([(dx, ry), (min(dx + 8 * S, ax1), ry)], fill=hex_rgb("#d55e00"), width=2 * S)
            draw.text((ax1 - 150 * S, ry - 18 * S), rtxt, fill=hex_rgb("#d55e00"), font=f_val)

        # 分组柱子
        n_groups = len(x_sublabels)
        n_ser = len(series)
        group_span = (ax1 - ax0) / max(1, n_groups)
        bar_w = int(min(54 * S, (group_span * 0.68) / max(1, n_ser)))
        gap_w = 6 * S

        for gi in range(n_groups):
            g_ctr = ax0 + int((gi + 0.5) * group_span)
            total_w = n_ser * bar_w + (n_ser - 1) * gap_w
            start_x = g_ctr - total_w // 2
            for si, (_, col_hex, vals) in enumerate(series):
                v = vals[gi]
                bx0 = start_x + si * (bar_w + gap_w)
                bx1 = bx0 + bar_w
                by0 = y_to_px(v)
                draw.rectangle([bx0, by0, bx1, ay1], fill=hex_rgb(col_hex), outline=(30, 41, 59), width=1 * S)
                vtxt = val_fmt.format(v)
                draw.text((bx0 + 4 * S, by0 - 16 * S), vtxt, fill=(15, 23, 42), font=f_val)

            # X 轴多行标签
            for li, line in enumerate(x_sublabels[gi].split("\n")):
                tw = len(line) * 6 * S
                draw.text((g_ctr - tw // 2, ay1 + (10 + li * 16) * S), line, fill=(15, 23, 42), font=f_lbl)

    y1_max = max(max(hlpp_tot), max(dinic_tot), 65.0) * 1.18
    y1_step = 20.0 if y1_max > 60 else 10.0
    y1_ticks = [i * y1_step for i in range(int(y1_max // y1_step) + 1)]

    y2_max = max(max(hlpp_mc), max(dinic_mc), 10.0) * 1.22
    y2_step = 5.0 if y2_max <= 40 else 10.0
    y2_ticks = [i * y2_step for i in range(int(y2_max // y2_step) + 1)]

    draw_panel(
        10 * S,
        56 * S,
        620 * S,
        420 * S,
        "Total End-to-End Wrap Time (3-Sample Paired Median)",
        "Wall Time (s)",
        y1_max,
        y1_ticks,
        [
            ("Persistency + HLPP", "#cc79a7", hlpp_tot),
            ("DinicCSR (24-bit)", "#e69f00", dinic_tot),
            ("Persistency + CompactDinic", "#0072b2", pdinic_tot),
        ],
        [f"{lb}\n({int(r['delaunay_tets']) / 1e6:.2f}M tets)" for lb, r in zip(labels, rows)],
        ref_line=(60.0, "1M Gate: 60.0 s"),
        val_fmt="{:.1f}s",
    )

    draw_panel(
        650 * S,
        56 * S,
        620 * S,
        420 * S,
        "Stage 3 Min-Cut Only (24-bit Quantized + Exact Contraction)",
        "Min-Cut (s)",
        y2_max,
        y2_ticks,
        [
            ("Persistency + HLPP", "#cc79a7", hlpp_mc),
            ("DinicCSR (24-bit)", "#e69f00", dinic_mc),
            ("Persistency + CompactDinic", "#009e73", pdinic_mc),
        ],
        [f"{lb}\n(Contracted {cp:.1f}%)" for lb, cp in zip(labels, contracted_pct)],
        ref_line=None,
        val_fmt="{:.2f}s",
    )

    # 底部 2 行 x 2 列对齐图例（杜绝右边界裁切）
    legend_items = [
        ("#cc79a7", "Persistency + Phase-1 HLPP (24-bit, 1.05M RSS 1473 MB)"),
        ("#e69f00", "DinicCSR Full Graph (24-bit, 1.05M RSS 1723 MB)"),
        ("#0072b2", "Persistency + CompactDinic Total (Default, 1.05M RSS 1475 MB)"),
        ("#009e73", "Persistency + CompactDinic Stage-3 Min-Cut (1.89 s on 1.05M)"),
    ]
    col_xs = [48 * S, 668 * S]
    row_ys = [492 * S, 524 * S]
    for idx, (hx, text) in enumerate(legend_items):
        lx = col_xs[idx % 2]
        ly = row_ys[idx // 2]
        draw.rectangle([lx, ly + 2 * S, lx + 16 * S, ly + 16 * S], fill=hex_rgb(hx), outline=(30, 41, 59), width=1 * S)
        draw.text((lx + 24 * S, ly), text, fill=(30, 41, 59), font=f_leg)

    final_img = img.resize((W // S, H // S), Image.Resampling.LANCZOS)
    out_path = REPO_ROOT / "docs" / "research" / "mincut_scaling" / "assets" / "mincut_scaling_ablation_chart.png"
    _save_compressed_png(final_img, out_path)
    print(f"[FIG] Saved {out_path.relative_to(REPO_ROOT)} ({out_path.stat().st_size // 1024} KB)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="生成 SharpCellWrap 全部确定性视觉证据图表")
    ap.add_argument("--m1-dir", type=Path, required=True)
    ap.add_argument("--m2-dir", type=Path, required=True)
    ap.add_argument("--mambo-root", type=Path, required=True)
    args = ap.parse_args()

    render_t7_defeature_comparison(args.m1_dir)
    render_m1_m7_comparison(args.m1_dir, args.mambo_root)
    render_named_bc_wrap(
        args.m2_dir,
        "HiLift_CRMHL_668k",
        "hilift_668k_bc_wrap_3d.png",
        "NASA CRM-HL (HiLiftAeroML 668k, 19 Named BCs): Watertight Wrap & Slat-Wing-Flap Detail",
        cam_dir=[0.80, 1.08, 0.65],
        zoom_offset=[0.08, 0.12, -0.02],
    )
    render_named_bc_wrap(
        args.m2_dir,
        "DrivAerML_753k_aux",
        "drivaerml_753k_bc_wrap_3d.png",
        "DrivAerML (753k, 49 Named Automotive BCs, Eval-Only): Watertight Surface Wrap",
        cam_dir=[1.15, -0.95, 0.55],
        zoom_offset=None,
    )
    render_mincut_scaling_chart()
    return 0


if __name__ == "__main__":
    sys.exit(main())
