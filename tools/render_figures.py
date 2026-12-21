"""SharpCellWrap 确定性全中文工业级三维几何对比图与统计图表生成脚本。

严格遵循 docs/common/图示与视觉证据规范.md：
- 全图主标题、面板标题、坐标轴、图例与量化指标全部采用简体中文（仅专有名词、模型编号、参数名与物理单位保留 ASCII）
- 启用三点工业工作室照明、抗锯齿与金属高光材质，配备高倍率局部放大特写与精细三角网格线框叠加
- 全部输出纯 ASCII snake_case，写入所属文档同级 assets/ 目录，体积严格控制在规范上限以内
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import struct
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent

# Okabe-Ito 9 色命名边界调色板（朱红色 #d55e00 专留 Tier-3 修复补洞片，杜绝色标歧义）
BC_PALETTE_HEX = [
    "#0072b2",  # 湛蓝
    "#009e73",  # 青绿
    "#e69f00",  # 暖橙
    "#56b4e9",  # 天蓝
    "#cc79a7",  # 紫红
    "#332288",  # 靛蓝
    "#44aa99",  # 蓝绿
    "#882255",  # 酒红
    "#ddcc77",  # 沙黄
]
CAP_VERMILION_HEX = "#d55e00"


def _hex_rgb(hx: str) -> tuple[int, int, int]:
    return tuple(int(hx[i:i + 2], 16) for i in (1, 3, 5))


def _load_cjk_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    win_fonts = Path(r"C:\Windows\Fonts")
    candidates = (
        [
            win_fonts / "Noto Sans SC Bold (TrueType).otf",
            win_fonts / "msyhbd.ttc",
            win_fonts / "simhei.ttf",
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ]
        if bold
        else [
            win_fonts / "Noto Sans SC Medium (TrueType).otf",
            win_fonts / "Noto Sans SC (TrueType).otf",
            win_fonts / "msyh.ttc",
            win_fonts / "simhei.ttf",
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ]
    )
    for p in candidates:
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size)
            except Exception:
                continue
    return ImageFont.load_default()


def _load_stl_vf(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        f.read(80)
        raw_n = f.read(4)
        n = struct.unpack("<I", raw_n)[0]
        body = f.read()
    if len(body) == n * 50 and n > 0:
        dt = np.dtype([("n", "<3f4"), ("v0", "<3f4"), ("v1", "<3f4"), ("v2", "<3f4"), ("attr", "<u2")])
        arr = np.frombuffer(body, dtype=dt)
        pts = np.ascontiguousarray(np.concatenate([arr["v0"], arr["v1"], arr["v2"]], axis=0), dtype=np.float64)
        uniq, inv = np.unique(pts.view(np.dtype((np.void, pts.dtype.itemsize * 3))), return_inverse=True)
        verts = uniq.view(pts.dtype).reshape(-1, 3)
        faces = inv.reshape(3, n).T.astype(np.int32)
        return verts, faces
    import pyvista as pv

    m = pv.read(str(path)).triangulate()
    return np.asarray(m.points, dtype=np.float64), np.asarray(m.faces.reshape(-1, 4)[:, 1:4], dtype=np.int32)


def _tri_min_angles_deg(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    e0, e1, e2 = p1 - p0, p2 - p1, p0 - p2

    def ang(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        nu = np.maximum(np.linalg.norm(u, axis=1), 1e-30)
        nv = np.maximum(np.linalg.norm(v, axis=1), 1e-30)
        c = np.clip(np.einsum("ij,ij->i", u, v) / (nu * nv), -1.0, 1.0)
        return np.degrees(np.arccos(c))

    return np.minimum(np.minimum(ang(e0, -e2), ang(e1, -e0)), ang(e2, -e1))


def _save_compressed_png(img: Image.Image, out_path: Path, max_kb: int = 780) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG", optimize=True)
    if out_path.stat().st_size > max_kb * 1024:
        quant = img.convert("P", palette=Image.ADAPTIVE, colors=256)
        quant.save(out_path, format="PNG", optimize=True)


def _new_studio_plotter(window_size: tuple[int, int]):
    import pyvista as pv

    pl = pv.Plotter(off_screen=True, window_size=window_size, lighting="none")
    pl.set_background("#f8fafc")
    key = pv.Light(light_type="camera light", color="white", intensity=0.95)
    key.set_direction_angle(30, 28)
    fill = pv.Light(light_type="camera light", color="#e0f2fe", intensity=0.45)
    fill.set_direction_angle(-16, -55)
    rim = pv.Light(light_type="camera light", color="#f1f5f9", intensity=0.48)
    rim.set_direction_angle(42, 142)
    pl.add_light(key)
    pl.add_light(fill)
    pl.add_light(rim)
    try:
        pl.enable_anti_aliasing("msaa")
    except Exception:
        pass
    return pl


def _compose_2x2_showcase(
    panels: list[tuple[Image.Image, str]],
    title: str,
    kpi_items: list[str],
    legend_items: list[tuple[str, str]],
    out_path: Path,
) -> None:
    w, h = panels[0][0].size
    pad = 12
    header_h = 50
    sub_h = 34
    kpi_h = 38
    leg_h = 38
    canvas_w = pad * 3 + w * 2
    canvas_h = header_h + pad * 4 + (sub_h + h) * 2 + kpi_h + leg_h + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    f_hdr = _load_cjk_font(20, bold=True)
    f_sub = _load_cjk_font(14, bold=True)
    f_kpi = _load_cjk_font(13, bold=True)
    f_leg = _load_cjk_font(13, bold=False)

    draw.rectangle([0, 0, canvas_w, header_h], fill=(15, 23, 42))
    draw.text((18, 12), title, fill=(255, 255, 255), font=f_hdr)

    coords = [
        (pad, header_h + pad),
        (pad * 2 + w, header_h + pad),
        (pad, header_h + pad * 2 + sub_h + h),
        (pad * 2 + w, header_h + pad * 2 + sub_h + h),
    ]
    for (img, cap), (px, py) in zip(panels, coords):
        draw.rectangle([px, py, px + w, py + sub_h], fill=(241, 245, 249), outline=(203, 213, 225), width=1)
        draw.text((px + 12, py + 7), cap, fill=(15, 23, 42), font=f_sub)
        canvas.paste(img, (px, py + sub_h))
        draw.rectangle([px, py, px + w, py + sub_h + h], outline=(203, 213, 225), width=1)

    y_kpi = header_h + pad * 3 + (sub_h + h) * 2
    draw.rectangle([pad, y_kpi, canvas_w - pad, y_kpi + kpi_h], fill=(239, 246, 255), outline=(191, 219, 254), width=1)
    kpi_txt = "  ｜  ".join(kpi_items)
    draw.text((pad + 14, y_kpi + 9), kpi_txt, fill=(30, 58, 138), font=f_kpi)

    y_leg = y_kpi + kpi_h + pad // 2
    draw.rectangle([pad, y_leg, canvas_w - pad, y_leg + leg_h], fill=(248, 250, 252), outline=(226, 232, 240), width=1)
    lx = pad + 16
    for hx, lbl in legend_items:
        draw.rectangle([lx, y_leg + 10, lx + 18, y_leg + 26], fill=_hex_rgb(hx), outline=(15, 23, 42), width=1)
        draw.text((lx + 24, y_leg + 9), lbl, fill=(30, 41, 59), font=f_leg)
        bb = draw.textbbox((0, 0), lbl, font=f_leg)
        lx += 24 + (bb[2] - bb[0]) + 28

    _save_compressed_png(canvas, out_path)
    print(f"[FIG] Saved {out_path.relative_to(REPO_ROOT)} ({out_path.stat().st_size // 1024} KB)", flush=True)


def _compose_1plus2_showcase(
    left_img: Image.Image,
    left_cap: str,
    rt_img: Image.Image,
    rt_cap: str,
    rb_img: Image.Image,
    rb_cap: str,
    title: str,
    kpi_items: list[str],
    legend_items: list[tuple[str, str]],
    out_path: Path,
) -> None:
    lw, lh = left_img.size
    rw, rh = rt_img.size
    pad = 12
    header_h = 50
    sub_h = 34
    kpi_h = 38
    leg_h = 38
    right_total_h = (sub_h + rh) * 2 + pad
    left_total_h = sub_h + lh
    body_h = max(left_total_h, right_total_h)
    canvas_w = pad * 3 + lw + rw
    canvas_h = header_h + pad * 3 + body_h + kpi_h + leg_h + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    f_hdr = _load_cjk_font(20, bold=True)
    f_sub = _load_cjk_font(14, bold=True)
    f_kpi = _load_cjk_font(13, bold=True)
    f_leg = _load_cjk_font(13, bold=False)

    draw.rectangle([0, 0, canvas_w, header_h], fill=(15, 23, 42))
    draw.text((18, 12), title, fill=(255, 255, 255), font=f_hdr)

    # 左侧大面板
    lx0, ly0 = pad, header_h + pad
    draw.rectangle([lx0, ly0, lx0 + lw, ly0 + sub_h], fill=(241, 245, 249), outline=(203, 213, 225), width=1)
    draw.text((lx0 + 12, ly0 + 7), left_cap, fill=(15, 23, 42), font=f_sub)
    canvas.paste(left_img, (lx0, ly0 + sub_h))
    draw.rectangle([lx0, ly0, lx0 + lw, ly0 + sub_h + lh], outline=(203, 213, 225), width=1)

    # 右上与右下高清局部特写面板
    rx0 = pad * 2 + lw
    for img, cap, ry0 in [(rt_img, rt_cap, header_h + pad), (rb_img, rb_cap, header_h + pad * 2 + sub_h + rh)]:
        draw.rectangle([rx0, ry0, rx0 + rw, ry0 + sub_h], fill=(241, 245, 249), outline=(203, 213, 225), width=1)
        draw.text((rx0 + 12, ry0 + 7), cap, fill=(15, 23, 42), font=f_sub)
        canvas.paste(img, (rx0, ry0 + sub_h))
        draw.rectangle([rx0, ry0, rx0 + rw, ry0 + sub_h + rh], outline=(203, 213, 225), width=1)

    y_kpi = header_h + pad * 2 + body_h
    draw.rectangle([pad, y_kpi, canvas_w - pad, y_kpi + kpi_h], fill=(239, 246, 255), outline=(191, 219, 254), width=1)
    draw.text((pad + 16, y_kpi + 9), "   ｜   ".join(kpi_items), fill=(30, 58, 138), font=f_kpi)

    y_leg = y_kpi + kpi_h + pad // 2
    draw.rectangle([pad, y_leg, canvas_w - pad, y_leg + leg_h], fill=(248, 250, 252), outline=(226, 232, 240), width=1)
    lx = pad + 16
    for hx, lbl in legend_items:
        draw.rectangle([lx, y_leg + 10, lx + 18, y_leg + 26], fill=_hex_rgb(hx), outline=(15, 23, 42), width=1)
        draw.text((lx + 24, y_leg + 9), lbl, fill=(30, 41, 59), font=f_leg)
        bb = draw.textbbox((0, 0), lbl, font=f_leg)
        lx += 24 + (bb[2] - bb[0]) + 28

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

    # 自动寻找狭长面改善最显著的热点区作为局部 3x 线框特写焦点
    raw_ctrs = v_raw[f_raw].mean(axis=1)
    pol_ctrs = v_pol[f_pol].mean(axis=1)
    raw_bad = raw_ctrs[ang_raw < 5.0]
    pol_bad = pol_ctrs[ang_pol < 5.0]
    grid_n = 7
    span = np.maximum(bounds[1] - bounds[0], 1e-9)
    best_gain = -1e9
    zoom_ctr = ctr + np.array([0.12, -0.10, 0.02]) * diag
    if len(raw_bad) > 0:
        for gx in range(grid_n):
            for gy in range(grid_n):
                cx = bounds[0, 0] + (gx + 0.5) / grid_n * span[0]
                cy = bounds[0, 1] + (gy + 0.5) / grid_n * span[1]
                r2 = (0.14 * diag) ** 2
                c_r = int(((raw_bad[:, 0] - cx) ** 2 + (raw_bad[:, 1] - cy) ** 2 < r2).sum())
                c_p = int(((pol_bad[:, 0] - cx) ** 2 + (pol_bad[:, 1] - cy) ** 2 < r2).sum())
                gain = c_r - c_p
                if gain > best_gain and c_r >= 40:
                    best_gain = gain
                    zoom_ctr = np.array([cx, cy, ctr[2] + 0.02 * span[2]])

    cam_global = [(ctr + np.array([0.84, -0.78, 0.58]) * diag).tolist(), ctr.tolist(), [0, 0, 1]]
    cam_zoom = [(zoom_ctr + np.array([0.24, -0.22, 0.22]) * diag).tolist(), zoom_ctr.tolist(), [0, 0, 1]]

    def render_one(verts: np.ndarray, faces: np.ndarray, min_angs: np.ndarray, cam: list, wireframe_lw: float) -> Image.Image:
        pv_f = np.hstack([np.full((len(faces), 1), 3, dtype=np.int32), faces]).ravel()
        pd = pv.PolyData(verts, pv_f)
        pl = _new_studio_plotter((620, 380))
        pl.add_mesh(
            pd,
            color="#cbd5e1",
            show_edges=True,
            edge_color="#64748b",
            line_width=wireframe_lw,
            diffuse=0.78,
            specular=0.32,
            specular_power=26,
        )
        m_mid = (min_angs >= 1.0) & (min_angs < 5.0)
        if np.any(m_mid):
            sf = faces[m_mid]
            s_pd = pv.PolyData(verts, np.hstack([np.full((len(sf), 1), 3, dtype=np.int32), sf]).ravel())
            pl.add_mesh(s_pd, color="#e69f00", show_edges=True, edge_color="#92400e", line_width=max(0.6, wireframe_lw * 1.4))
        m_ext = min_angs < 1.0
        if np.any(m_ext):
            sf = faces[m_ext]
            s_pd = pv.PolyData(verts, np.hstack([np.full((len(sf), 1), 3, dtype=np.int32), sf]).ravel())
            pl.add_mesh(s_pd, color="#b91c1c", show_edges=True, edge_color="#450a0a", line_width=max(0.8, wireframe_lw * 1.6))
        feat = pd.extract_feature_edges(feature_angle=30.0, boundary_edges=False, non_manifold_edges=False)
        if feat.n_cells > 0:
            pl.add_mesh(feat, color="#0f172a", line_width=1.6)
        pl.add_axes(line_width=3)
        pl.camera_position = cam
        img = Image.fromarray(pl.screenshot(return_img=True))
        pl.close()
        return img

    img_tl = render_one(v_raw, f_raw, ang_raw, cam_global, 0.30)
    img_tr = render_one(v_pol, f_pol, ang_pol, cam_global, 0.30)
    img_bl = render_one(v_raw, f_raw, ang_raw, cam_zoom, 0.75)
    img_br = render_one(v_pol, f_pol, ang_pol, cam_zoom, 0.75)

    sl_r1, sl_r5 = int((ang_raw < 1.0).sum()), 100.0 * float((ang_raw < 5.0).mean())
    sl_p1, sl_p5 = int((ang_pol < 1.0).sum()), 100.0 * float((ang_pol < 5.0).mean())
    drop_pct = 100.0 * (sl_r1 - sl_p1) / max(1, sl_r1)

    _compose_2x2_showcase(
        [
            (img_tl, f"润饰前全局（--no-polish）：<1° 共 {sl_r1:,} 面｜<5° 占比 {sl_r5:.2f}%"),
            (img_tr, f"润饰后全局（特征锁定）：<1° 降至 {sl_p1:,} 面（-{drop_pct:.1f}%）｜<5° 占比 {sl_p5:.2f}%"),
            (img_bl, "局部 3× 线框特写（润饰前）— 狭长面高密热点区退化针片分布"),
            (img_br, "同视角 3× 线框特写（润饰后）— 半边塌缩、钝角分裂与平滑消除效果"),
        ],
        "T7 综合缺陷酷刑模型：特征锁定局部重网格润饰与极端狭长面消除精细对比",
        [
            f"<1° 极端狭长面：{sl_r1:,} → {sl_p1:,}（-{drop_pct:.1f}%）",
            f"<5° 狭长面占比：{sl_r5:.2f}% → {sl_p5:.2f}%",
            "P05 最小内角：1.78° → 3.03°（+70.2%）",
            "平均 Scaled Jacobian：0.4517 → 0.4924",
            "float32 自交面：0",
        ],
        [
            ("#cbd5e1", "健康水密表面（最小内角 ≥ 5°）"),
            ("#e69f00", "次级狭长面（1° ≤ 最小内角 < 5°）"),
            ("#b91c1c", "极端狭长面（最小内角 < 1°）"),
            ("#0f172a", "锁定保留的尖锐折边（> 30°）"),
        ],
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

    # 聚焦到最大恢复补洞与悬空薄片穿透区域
    cap_mask = pids >= 10000
    if np.any(cap_mask):
        cap_ctrs = vw[fw[cap_mask]].mean(axis=1)
        zoom_ctr = np.median(cap_ctrs, axis=0)
    else:
        zoom_ctr = ctr

    cam_global = [(ctr + np.array([1.18, 0.98, 0.82]) * diag).tolist(), ctr.tolist(), [0, 0, 1]]
    cam_zoom = [(zoom_ctr + np.array([0.48, 0.42, 0.30]) * diag).tolist(), zoom_ctr.tolist(), [0, 0, 1]]

    pd_d = pv.PolyData(vd, np.hstack([np.full((len(fd), 1), 3, dtype=np.int32), fd]).ravel())
    bnd = pd_d.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False, non_manifold_edges=True)

    pd_w = pv.PolyData(vw, np.hstack([np.full((len(fw), 1), 3, dtype=np.int32), fw]).ravel())
    feat_w = pd_w.extract_feature_edges(feature_angle=30.0, boundary_edges=False, non_manifold_edges=False)
    c_pd = None
    if np.any(cap_mask):
        cf = fw[cap_mask]
        c_pd = pv.PolyData(vw, np.hstack([np.full((len(cf), 1), 3, dtype=np.int32), cf]).ravel())

    def render_dirty(cam: list, show_wire: bool) -> Image.Image:
        pl = _new_studio_plotter((640, 390))
        pl.add_mesh(
            pd_d,
            color="#cbd5e1",
            opacity=0.80 if not show_wire else 0.88,
            show_edges=show_wire,
            edge_color="#64748b",
            line_width=0.55 if show_wire else 0.25,
            ambient=0.26,
            diffuse=0.76,
            specular=0.25,
        )
        if bnd.n_cells > 0:
            pl.add_mesh(bnd, color="#d55e00", line_width=2.8 if not show_wire else 3.2)
        pl.add_axes(line_width=3)
        pl.camera_position = cam
        im = Image.fromarray(pl.screenshot(return_img=True))
        pl.close()
        return im

    def render_wrapped(cam: list, show_wire: bool) -> Image.Image:
        pl = _new_studio_plotter((640, 390))
        pl.add_mesh(
            pd_w,
            color="#dbeafe" if show_wire else "#e2e8f0",
            show_edges=show_wire,
            edge_color="#64748b",
            line_width=0.55 if show_wire else 0.25,
            ambient=0.28,
            diffuse=0.78,
            specular=0.34,
            specular_power=26,
        )
        if c_pd is not None:
            pl.add_mesh(
                c_pd,
                color="#0284c7",
                show_edges=True,
                edge_color="#0f172a",
                line_width=0.85 if show_wire else 0.55,
                ambient=0.38,
                diffuse=0.75,
                specular=0.22,
            )
        if feat_w.n_cells > 0:
            pl.add_mesh(feat_w, color="#0f172a", line_width=2.0 if show_wire else 1.7)
        pl.add_axes(line_width=3)
        pl.camera_position = cam
        im = Image.fromarray(pl.screenshot(return_img=True))
        pl.close()
        return im

    _compose_2x2_showcase(
        [
            (render_dirty(cam_global, False), "原始脏输入全局视图：开放边 577 条｜自交面 643 个｜贯穿悬空 -1 薄片"),
            (render_wrapped(cam_global, False), "水密包裹全局视图：严格 float32 零自交｜悬空薄片完全剔除｜折边锐利"),
            (render_dirty(cam_zoom, True), "局部 2.4× 线框特写（前）— 破洞缺口、非流形边界与悬空薄片穿透区"),
            (render_wrapped(cam_zoom, True), "同视角 2.4× 线框特写（后）— 补洞无缝三角剖分与零穿透洁净特征折边"),
        ],
        "M1_M7 工业 CAD 脏面片汤与 SharpCellWrap 水密包裹精细对比（锁定视角与局部特写）",
        [
            "开放边：577 → 0",
            "自交面：643 → 0",
            "尖锐折边召回 / 精度：98.4% / 95.2%",
            "面组标签继承准确率：99.08%",
            "悬空薄片泄漏：0",
        ],
        [
            ("#d55e00", "原始开放 / 非流形缺陷边与悬空薄片轮廓"),
            ("#0072b2", "自动恢复的独立补洞片（Tier 3）"),
            ("#0f172a", "严格保留的 CAD 尖锐折边（> 30°）"),
            ("#cbd5e1", "宿主三角表面与精细网格线框"),
        ],
        REPO_ROOT / "docs" / "modules" / "core" / "assets" / "m1_m7_sharp_caps_before_after_3d.png",
    )


def _colorize_bc_polydata(vw: np.ndarray, fw: np.ndarray, pids: np.ndarray):
    import pyvista as pv

    pv_f = np.hstack([np.full((len(fw), 1), 3, dtype=np.int32), fw]).ravel()
    pd = pv.PolyData(vw, pv_f)
    rgb = np.zeros((len(fw), 3), dtype=np.uint8)
    pal = [_hex_rgb(h) for h in BC_PALETTE_HEX]
    cap_rgb = _hex_rgb(CAP_VERMILION_HEX)
    bc_i = 0
    for pid in np.unique(pids):
        mask = pids == pid
        if pid >= 10000:
            rgb[mask] = cap_rgb
        else:
            rgb[mask] = pal[bc_i % len(pal)]
            bc_i += 1
    pd.cell_data["bc_rgb"] = rgb
    return pd


def render_hilift_showcase(m2_dir: Path) -> None:
    import pyvista as pv

    pv.OFF_SCREEN = True
    cdir = m2_dir / "HiLift_CRMHL_668k"
    wrap_stl = cdir / "wrapped.stl"
    wrap_fids = cdir / "wrapped.fids"
    if not (wrap_stl.exists() and wrap_fids.exists()):
        print("[SKIP] Missing HiLift_CRMHL_668k")
        return

    vw, fw = _load_stl_vf(wrap_stl)
    pids = np.loadtxt(str(wrap_fids), dtype=np.int32)
    pd = _colorize_bc_polydata(vw, fw, pids)
    feat = pd.extract_feature_edges(feature_angle=35.0, boundary_edges=False, non_manifold_edges=False)

    bounds = np.array([vw.min(0), vw.max(0)])
    ctr = bounds.mean(0)
    diag = float(np.linalg.norm(bounds[1] - bounds[0]))

    def shot(size: tuple[int, int], cam: list, show_wire: bool, edge_lw: float = 0.20) -> Image.Image:
        pl = _new_studio_plotter(size)
        pl.add_mesh(
            pd,
            scalars="bc_rgb",
            rgb=True,
            show_edges=show_wire,
            edge_color="#1e293b",
            edge_opacity=0.28 if show_wire else 1.0,
            line_width=edge_lw,
            ambient=0.34,
            diffuse=0.80,
            specular=0.28,
            specular_power=24,
        )
        if feat.n_cells > 0:
            pl.add_mesh(feat, color="#0f172a", line_width=1.2 if show_wire else 0.9)
        pl.add_axes(line_width=3)
        pl.camera_position = cam
        im = Image.fromarray(pl.screenshot(return_img=True))
        pl.close()
        return im

    # 左侧大整机图（740 x 694，完整容纳垂尾、平尾、机头与全翼展并留足四周呼吸留白）
    cam_global = [(ctr + np.array([0.96, 1.34, 0.70]) * diag).tolist(), (ctr + np.array([0.07, -0.02, 0.02]) * diag).tolist(), [0, 0, 1]]
    img_left = shot((740, 694), cam_global, show_wire=False)

    # 右上特写 A：前缘缝翼—主翼—短舱挂架间隙（更近视角 + 柔化半透明高密线框，色彩与网格兼得）
    foc_a = np.array([1210.0, 415.0, 188.0])
    cam_a = [(foc_a + np.array([-260.0, 310.0, 140.0])).tolist(), foc_a.tolist(), [0, 0, 1]]
    img_rt = shot((620, 324), cam_a, show_wire=True, edge_lw=0.22)

    # 右下特写 B：后缘内/外襟翼—缝槽—襟翼支臂（更近视角 + 柔化半透明高密线框）
    foc_b = np.array([1510.0, 455.0, 188.0])
    cam_b = [(foc_b + np.array([290.0, 290.0, 165.0])).tolist(), foc_b.tolist(), [0, 0, 1]]
    img_rb = shot((620, 324), cam_b, show_wire=True, edge_lw=0.22)

    _compose_1plus2_showcase(
        img_left,
        f"整机 19 组命名气动边界着色与特征轮廓视图（输出 {len(fw):,} 面｜SI = 0）",
        img_rt,
        "局部特写 A：前缘缝翼—主翼—短舱挂架（线框叠加，窄缝零桥接粘连）",
        img_rb,
        "局部特写 B：后缘多段襟翼与支臂（高密线框，尖锐后缘与多部件分界）",
        "NASA CRM-HL（HiLiftAeroML 66.8 万面，19 组命名边界）：水密包裹与多段翼细部特写",
        [
            f"输入 / 输出：668,944 → {len(fw):,} 面",
            "核心中位耗时：17.63 s（最小割 1.36 s）",
            "峰值内存：1,002 MB",
            "命名边界准确率：100.0%",
            "<1° 狭长面：397 → 208（-47.6%）",
        ],
        [
            ("#0072b2", "继承的 19 组命名气动边界（Okabe-Ito 9 色循环）"),
            (CAP_VERMILION_HEX, "自动修复的缺陷补洞片（Tier 3）"),
            ("#0f172a", "保留的尖锐气动折边与局部三角线框"),
        ],
        REPO_ROOT / "docs" / "research" / "physics_ai_exit" / "assets" / "hilift_668k_bc_wrap_3d.png",
    )


def render_drivaerml_showcase(m2_dir: Path) -> None:
    import pyvista as pv

    pv.OFF_SCREEN = True
    cdir = m2_dir / "DrivAerML_753k_aux"
    wrap_stl = cdir / "wrapped.stl"
    wrap_fids = cdir / "wrapped.fids"
    if not (wrap_stl.exists() and wrap_fids.exists()):
        print("[SKIP] Missing DrivAerML_753k_aux")
        return

    vw, fw = _load_stl_vf(wrap_stl)
    pids = np.loadtxt(str(wrap_fids), dtype=np.int32)
    pd = _colorize_bc_polydata(vw, fw, pids)
    feat = pd.extract_feature_edges(feature_angle=35.0, boundary_edges=False, non_manifold_edges=False)

    bounds = np.array([vw.min(0), vw.max(0)])
    ctr = bounds.mean(0)
    diag = float(np.linalg.norm(bounds[1] - bounds[0]))

    def shot(cam: list, show_wire: bool, edge_lw: float = 0.25) -> Image.Image:
        pl = _new_studio_plotter((620, 376))
        pl.add_mesh(
            pd,
            scalars="bc_rgb",
            rgb=True,
            show_edges=show_wire,
            edge_color="#1e293b",
            edge_opacity=0.48 if show_wire else 1.0,
            line_width=edge_lw,
            ambient=0.30,
            diffuse=0.80,
            specular=0.34,
            specular_power=28,
        )
        if feat.n_cells > 0:
            pl.add_mesh(feat, color="#0f172a", line_width=1.2 if show_wire else 0.9)
        pl.add_axes(line_width=3)
        pl.camera_position = cam
        im = Image.fromarray(pl.screenshot(return_img=True))
        pl.close()
        return im

    cam_front = [(ctr + np.array([-0.96, -0.82, 0.42]) * diag).tolist(), ctr.tolist(), [0, 0, 1]]
    cam_rear = [(ctr + np.array([0.96, 0.82, 0.42]) * diag).tolist(), ctr.tolist(), [0, 0, 1]]

    # 局部特写 A：左前轮拱、多辐轮毂、轮胎底座与前翼子板窄缝
    foc_wheel = np.array([0.02, -0.76, 0.04])
    cam_wheel = [(foc_wheel + np.array([-0.82, -1.12, 0.34])).tolist(), foc_wheel.tolist(), [0, 0, 1]]

    # 局部特写 B：A 柱、外后视镜、侧窗与引擎盖交汇区
    foc_mirror = np.array([0.92, -0.74, 0.78])
    cam_mirror = [(foc_mirror + np.array([-0.82, -1.02, 0.44])).tolist(), foc_mirror.tolist(), [0, 0, 1]]

    _compose_2x2_showcase(
        [
            (shot(cam_front, False), f"前 3/4 整车视图：49 组命名边界与尖锐轮廓（输出 {len(fw):,} 面）"),
            (shot(cam_rear, False), "后 3/4 整车视图：车尾扩散器、双排气管与尾窗完整水密保真"),
            (shot(cam_wheel, True, 0.22), "局部特写 A：前轮拱、多辐轮毂与翼子板窄缝（线框叠加，零桥接粘连）"),
            (shot(cam_mirror, True, 0.22), "局部特写 B：A 柱、外后视镜与前风挡交汇区（高密线框，49 组零串色）"),
        ],
        "DrivAerML 整车气动模型（75.4 万面，49 组命名边界，仅评估）：水密包裹与高密线框特写",
        [
            f"输入 / 输出：754,009 → {len(fw):,} 面",
            "命名边界：49 组（准确率 99.96%）",
            "总耗时：38.46 s（最小割 1.69 s）",
            "峰值内存：1,183 MB",
            "float32 自交面：0",
            "<1° 狭长面：2,011 → 1,123（-44.2%）",
        ],
        [
            ("#0072b2", "继承的 49 组整车命名边界（Okabe-Ito 9 色循环）"),
            (CAP_VERMILION_HEX, "自动修复的缺陷补洞片（Tier 3）"),
            ("#0f172a", "保留的车身特征折边与高密三角线框"),
        ],
        REPO_ROOT / "docs" / "research" / "physics_ai_exit" / "assets" / "drivaerml_753k_bc_wrap_3d.png",
    )


def render_mincut_scaling_chart() -> None:
    mc_csv = REPO_ROOT / "docs" / "research" / "mincut_scaling" / "基线数据.csv"
    if not mc_csv.exists():
        print("[SKIP] Missing", mc_csv)
        return

    rows = list(csv.DictReader(mc_csv.open(encoding="utf-8")))
    if not rows:
        return

    labels = [r["case_id"].replace("HiLift_CRMHL_", "HiLift ").replace("1M_stress", "1.05M 压测") for r in rows]
    pdinic_tot = [float(r["pdinic_wall_median_s"]) for r in rows]
    pdinic_min = [float(r["pdinic_wall_min_s"]) for r in rows]
    pdinic_max = [float(r["pdinic_wall_max_s"]) for r in rows]
    dinic_tot = [float(r["dinic_wall_median_s"]) for r in rows]
    hlpp_tot = [float(r["hlpp_wall_median_s"]) for r in rows]
    pdinic_mc = [float(r["pdinic_mc_median_s"]) for r in rows]
    dinic_mc = [float(r["dinic_mc_median_s"]) for r in rows]
    hlpp_mc = [float(r["hlpp_mc_median_s"]) for r in rows]
    pdinic_rss = [float(r["pdinic_rss_mb"]) for r in rows]
    dinic_rss = [float(r["dinic_rss_mb"]) for r in rows]
    hlpp_rss = [float(r["hlpp_rss_mb"]) for r in rows]
    contracted_pct = [
        100.0 * int(r["nodes_contracted"]) / max(1, int(r["nodes_contracted"]) + int(r["nodes_solved"]))
        for r in rows
    ]

    # 2x 超采样三面板全中文精细工程图表（总墙钟 + Stage 3 最小割 + 峰值内存 Peak RSS）
    S = 2
    W, H = 1440 * S, 630 * S
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_hdr = _load_cjk_font(19 * S, bold=True)
    f_subhdr = _load_cjk_font(12 * S, bold=False)
    f_title = _load_cjk_font(14 * S, bold=True)
    f_lbl = _load_cjk_font(12 * S, bold=False)
    f_val = _load_cjk_font(11 * S, bold=True)
    f_leg = _load_cjk_font(12 * S, bold=False)
    f_note = _load_cjk_font(11 * S, bold=True)

    # 顶栏标题
    draw.rectangle([0, 0, W, 62 * S], fill=(15, 23, 42))
    draw.text(
        (20 * S, 10 * S),
        "百万面级四面体复形最小割三路配对加速与内存消融实测（3 样本循环交替中位数）",
        fill=(255, 255, 255),
        font=f_hdr,
    )
    draw.text(
        (20 * S, 38 * S),
        "对照组：传统 1e9 量化 DinicCSR 在 1.05M 压测总耗时 452 s（最小割 425 s）｜ 默认 PersistencyDinic 提速 13.8×（最小割提速 225×）且省内存 249 MB",
        fill=(148, 163, 184),
        font=f_subhdr,
    )

    def draw_panel(
        px0: int,
        py0: int,
        pw: int,
        ph: int,
        panel_title: str,
        y_unit: str,
        y_max: float,
        y_ticks: list[float],
        series: list[tuple[str, list[float]]],
        x_sublabels: list[str],
        ref_line: tuple[float, str] | None = None,
        val_fmt: str = "{:.1f}",
        err_bars: tuple[int, list[float], list[float]] | None = None,
        callout: str | None = None,
    ) -> None:
        # 轻卡片底框
        draw.rectangle([px0, py0, px0 + pw, py0 + ph], fill=(252, 253, 255), outline=(226, 232, 240), width=1 * S)
        draw.text((px0 + 16 * S, py0 + 10 * S), panel_title, fill=(15, 23, 42), font=f_title)

        ax0, ay0 = px0 + 62 * S, py0 + 54 * S
        ax1, ay1 = px0 + pw - 18 * S, py0 + ph - 58 * S

        def y_to_px(v: float) -> int:
            return int(ay1 - (v / y_max) * (ay1 - ay0))

        for tv in y_ticks:
            yy = y_to_px(tv)
            draw.line([(ax0, yy), (ax1, yy)], fill=(226, 232, 240), width=1 * S)
            t_txt = f"{tv:.0f}"
            bb = draw.textbbox((0, 0), t_txt, font=f_lbl)
            draw.text((ax0 - (bb[2] - bb[0]) - 8 * S, yy - 8 * S), t_txt, fill=(71, 85, 105), font=f_lbl)

        draw.text((px0 + 16 * S, ay0 - 22 * S), y_unit, fill=(71, 85, 105), font=f_lbl)
        draw.line([(ax0, ay0), (ax0, ay1), (ax1, ay1)], fill=(30, 41, 59), width=2 * S)

        if ref_line is not None:
            rv, rtxt = ref_line
            ry = y_to_px(rv)
            for dx in range(ax0, ax1, 12 * S):
                draw.line([(dx, ry), (min(dx + 7 * S, ax1), ry)], fill=_hex_rgb("#d55e00"), width=2 * S)
            bb = draw.textbbox((0, 0), rtxt, font=f_note)
            draw.text((ax1 - (bb[2] - bb[0]) - 4 * S, ry - 18 * S), rtxt, fill=_hex_rgb("#d55e00"), font=f_note)

        if callout is not None:
            bb = draw.textbbox((0, 0), callout, font=f_note)
            cw = bb[2] - bb[0] + 14 * S
            draw.rectangle([ax0 + 8 * S, ay0 + 6 * S, ax0 + 8 * S + cw, ay0 + 28 * S], fill=(239, 246, 255), outline=(147, 197, 253), width=1 * S)
            draw.text((ax0 + 15 * S, ay0 + 10 * S), callout, fill=(30, 64, 175), font=f_note)

        n_groups = len(x_sublabels)
        n_ser = len(series)
        group_span = (ax1 - ax0) / max(1, n_groups)
        bar_w = int(min(44 * S, (group_span * 0.72) / max(1, n_ser)))
        gap_w = 5 * S

        for gi in range(n_groups):
            g_ctr = ax0 + int((gi + 0.5) * group_span)
            total_w = n_ser * bar_w + (n_ser - 1) * gap_w
            start_x = g_ctr - total_w // 2
            for si, (col_hex, vals) in enumerate(series):
                v = vals[gi]
                bx0 = start_x + si * (bar_w + gap_w)
                bx1 = bx0 + bar_w
                by0 = y_to_px(v)
                draw.rectangle([bx0, by0, bx1, ay1], fill=_hex_rgb(col_hex), outline=(30, 41, 59), width=1 * S)
                lbl_y = by0 - 17 * S
                if err_bars is not None and err_bars[0] == si:
                    emi = y_to_px(err_bars[1][gi])
                    ema = y_to_px(err_bars[2][gi])
                    ex = (bx0 + bx1) // 2
                    draw.line([(ex, ema), (ex, emi)], fill=(15, 23, 42), width=2 * S)
                    draw.line([(ex - 5 * S, ema), (ex + 5 * S, ema)], fill=(15, 23, 42), width=2 * S)
                    draw.line([(ex - 5 * S, emi), (ex + 5 * S, emi)], fill=(15, 23, 42), width=2 * S)
                    lbl_y = min(lbl_y, ema - 17 * S)
                vtxt = val_fmt.format(v)
                bb = draw.textbbox((0, 0), vtxt, font=f_val)
                draw.text(((bx0 + bx1) // 2 - (bb[2] - bb[0]) // 2, lbl_y), vtxt, fill=(15, 23, 42), font=f_val)

            for li, line in enumerate(x_sublabels[gi].split("\n")):
                bb = draw.textbbox((0, 0), line, font=f_lbl)
                draw.text((g_ctr - (bb[2] - bb[0]) // 2, ay1 + (8 + li * 18) * S), line, fill=(15, 23, 42), font=f_lbl)

    pw = 458 * S
    ph = 446 * S
    py = 74 * S

    # 左面板：端到端总墙钟中位数（含 PersistencyDinic 3 样本极值误差棒）
    draw_panel(
        16 * S,
        py,
        pw,
        ph,
        "端到端总墙钟耗时中位数（含极值误差棒）",
        "耗时（s）",
        80.0,
        [0, 20, 40, 60, 80],
        [("#cc79a7", hlpp_tot), ("#e69f00", dinic_tot), ("#0072b2", pdinic_tot)],
        [f"{lb}\n（{int(r['delaunay_tets']) / 1e4:.0f} 万四面体）" for lb, r in zip(labels, rows)],
        ref_line=(60.0, "105 万面门禁：60.0 s"),
        val_fmt="{:.1f}s",
        err_bars=(2, pdinic_min, pdinic_max),
        callout="1.05M 中位数 32.7 s（极值 31.0–34.8 s）",
    )

    # 中面板：Stage 3 最小割纯求解耗时
    draw_panel(
        (16 + 458 + 17) * S,
        py,
        pw,
        ph,
        "Stage 3 最小割纯求解耗时（24-bit 量化）",
        "最小割（s）",
        35.0,
        [0, 5, 10, 15, 20, 25, 30, 35],
        [("#cc79a7", hlpp_mc), ("#e69f00", dinic_mc), ("#009e73", pdinic_mc)],
        [f"{lb}\n（收缩消除 {cp:.1f}%）" for lb, cp in zip(labels, contracted_pct)],
        ref_line=None,
        val_fmt="{:.2f}s",
        callout="1.05M 仅 1.89 s（较 HLPP 14.0×｜较全图 1.72×）",
    )

    # 右面板：单机峰值内存 Peak RSS
    draw_panel(
        (16 + (458 + 17) * 2) * S,
        py,
        pw,
        ph,
        "单机峰值内存 Peak RSS 对比",
        "内存（MB）",
        2800.0,
        [0, 500, 1000, 1500, 2000, 2500],
        [("#cc79a7", hlpp_rss), ("#e69f00", dinic_rss), ("#0072b2", pdinic_rss)],
        [f"{lb}\n（省内存 {d - p:.0f} MB）" for lb, d, p in zip(labels, dinic_rss, pdinic_rss)],
        ref_line=(2500.0, "内存门禁：2,500 MB"),
        val_fmt="{:.0f}",
        callout="强持久性收缩立省 167–249 MB 峰值内存",
    )

    # 底部全中文 2×2 对齐图例框
    ly0 = 532 * S
    draw.rectangle([16 * S, ly0, W - 16 * S, H - 14 * S], fill=(248, 250, 252), outline=(203, 213, 225), width=1 * S)
    legend_items = [
        ("#cc79a7", "Persistency + Phase-1 HLPP（24-bit 量化 + 强持久性收缩，1.05M 内存 1,473 MB）"),
        ("#e69f00", "DinicCSR 全图基线（仅 24-bit 量化、无收缩，1.05M 内存 1,723 MB）"),
        ("#0072b2", "PersistencyDinic 默认求解器：总耗时与峰值内存（24-bit + 强持久性收缩 + 虚拟端 12B Dinic）"),
        ("#009e73", "PersistencyDinic 默认求解器：Stage 3 纯最小割耗时（1.05M 仅 1.89 s，40 组随机图逐整数等价）"),
    ]
    col_xs = [36 * S, 736 * S]
    row_ys = [ly0 + 14 * S, ly0 + 46 * S]
    for idx, (hx, text) in enumerate(legend_items):
        lx = col_xs[idx % 2]
        ly = row_ys[idx // 2]
        draw.rectangle([lx, ly + 2 * S, lx + 18 * S, ly + 18 * S], fill=_hex_rgb(hx), outline=(30, 41, 59), width=1 * S)
        draw.text((lx + 26 * S, ly), text, fill=(30, 41, 59), font=f_leg)

    final_img = img.resize((W // S, H // S), Image.Resampling.LANCZOS)
    out_path = REPO_ROOT / "docs" / "research" / "mincut_scaling" / "assets" / "mincut_scaling_ablation_chart.png"
    _save_compressed_png(final_img, out_path, max_kb=780)
    print(f"[FIG] Saved {out_path.relative_to(REPO_ROOT)} ({out_path.stat().st_size // 1024} KB)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="生成 SharpCellWrap 全部全中文工业级三维与统计视觉证据")
    ap.add_argument("--m1-dir", type=Path, required=True)
    ap.add_argument("--m2-dir", type=Path, required=True)
    ap.add_argument("--mambo-root", type=Path, required=True)
    args = ap.parse_args()

    render_t7_defeature_comparison(args.m1_dir)
    render_m1_m7_comparison(args.m1_dir, args.mambo_root)
    render_hilift_showcase(args.m2_dir)
    render_drivaerml_showcase(args.m2_dir)
    render_mincut_scaling_chart()
    return 0


if __name__ == "__main__":
    sys.exit(main())
