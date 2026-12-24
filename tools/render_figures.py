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


def render_gpu_acceleration_chart() -> None:
    """绘制全中文百万面级 8 阶段耗时剖析（阿姆达尔边界）与 NVIDIA Warp GPU 端到端加速对比图。"""
    csv_path = REPO_ROOT / "docs" / "research" / "gpu_acceleration" / "基线数据.csv"
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    S = 2
    W, H = 1440 * S, 640 * S
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_hdr = _load_cjk_font(20 * S, bold=True)
    f_sub = _load_cjk_font(15 * S, bold=True)
    f_axis = _load_cjk_font(12 * S, bold=False)
    f_val = _load_cjk_font(11 * S, bold=True)
    f_lbl = _load_cjk_font(12 * S, bold=True)
    f_leg = _load_cjk_font(12 * S, bold=False)

    draw.rectangle([0, 0, W, 56 * S], fill=(15, 23, 42))
    draw.text(
        (20 * S, 14 * S),
        "百万面级 C++ 子阶段剖析（阿姆达尔边界）与 NVIDIA Warp RTX 4060 Ti 端到端算子加速实测",
        fill=(255, 255, 255),
        font=f_hdr,
    )

    # 左面板：3 组公开网格 8 阶段堆叠占比（水平堆叠条形图，清晰区分 GPU 可并行查询与 CPU 精确谓词/拓扑）
    lx, ly, lw, lh = 16 * S, 72 * S, 696 * S, 456 * S
    draw.rectangle([lx, ly, lx + lw, ly + lh], fill=(248, 250, 252), outline=(203, 213, 225), width=1 * S)
    draw.rectangle([lx, ly, lx + lw, ly + 36 * S], fill=(241, 245, 249), outline=(203, 213, 225), width=1 * S)
    draw.text((lx + 14 * S, ly + 8 * S), "C++ 核心 8 阶段墙钟耗时堆叠（3 样本中位数｜区分 GPU 可加速与精确谓词段）", fill=(15, 23, 42), font=f_sub)

    stage_specs = [
        ("t_stage3_wv_s", "#0072b2", "Stage 3 绕数/射线查询（可 GPU 化）"),
        ("t_stage6_s", "#56b4e9", "Stage 6 边界最近点投影（可 GPU 化）"),
        ("t_stage1_s", "#d55e00", "Stage 1 精确共细化（CPU 精确谓词）"),
        ("t_stage2_s", "#e69f00", "Stage 2 约束 Delaunay（CPU 精确谓词）"),
        ("t_stage3_mc_tot", "#cc79a7", "Stage 3 赋权与持久性最小割（CPU 图算子）"),
        ("t_stage45_s", "#009e73", "Stage 4/5 流形与 float32 自交剥离"),
        ("t_polish_s", "#332288", "Stage 5.5 特征锁定润饰（动态拓扑）"),
    ]
    case_names = ["AeroZoo 380k\n（112 万四面体）", "HiLift 668k\n（240 万四面体）", "HiLift 1.05M\n（357 万四面体）"]

    bx0, bx1 = lx + 142 * S, lx + lw - 24 * S
    by0, by1 = ly + 72 * S, ly + lh - 114 * S
    max_s = 40.0
    for tk in [0, 5, 10, 15, 20, 25, 30, 35, 40]:
        tx = int(bx0 + (bx1 - bx0) * (tk / max_s))
        draw.line([(tx, by0 - 6 * S), (tx, by1)], fill=(226, 232, 240), width=1 * S)
        lbl = f"{tk}s"
        bb = draw.textbbox((0, 0), lbl, font=f_axis)
        draw.text((tx - (bb[2] - bb[0]) // 2, by1 + 6 * S), lbl, fill=(71, 85, 105), font=f_axis)
    draw.line([(bx0, by0 - 6 * S), (bx0, by1)], fill=(100, 116, 139), width=1 * S)
    draw.line([(bx0, by1), (bx1, by1)], fill=(100, 116, 139), width=1 * S)

    row_h = (by1 - by0) // 3
    bar_h = int(row_h * 0.48)
    for ri, row in enumerate(rows):
        yc = by0 + int((ri + 0.5) * row_h)
        y_top, y_bot = yc - bar_h // 2, yc + bar_h // 2
        for li, ln in enumerate(case_names[ri].split("\n")):
            draw.text((lx + 14 * S, y_top + (2 + li * 18) * S), ln, fill=(15, 23, 42), font=f_lbl)

        cur_x = float(bx0)
        tot_s = float(row["t_total_s"])
        gpu_able = float(row["t_stage3_wv_s"]) + float(row["t_stage6_s"])
        vals = {
            "t_stage3_wv_s": float(row["t_stage3_wv_s"]),
            "t_stage6_s": float(row["t_stage6_s"]),
            "t_stage1_s": float(row["t_stage1_s"]),
            "t_stage2_s": float(row["t_stage2_s"]),
            "t_stage3_mc_tot": float(row["t_stage3_wt_s"]) + float(row["t_stage3_mc_s"]),
            "t_stage45_s": float(row["t_stage45_s"]),
            "t_polish_s": float(row["t_polish_s"]),
        }
        for key, hx, _ in stage_specs:
            seg_w = (bx1 - bx0) * (vals[key] / max_s)
            draw.rectangle([int(cur_x), y_top, int(cur_x + seg_w), y_bot], fill=_hex_rgb(hx), outline=(255, 255, 255), width=1 * S)
            cur_x += seg_w

        # 标注总墙钟与 GPU 可并行占比
        gpu_pct = gpu_able / tot_s * 100.0
        tag = f"总计 {tot_s:.1f}s（可 GPU 化 {gpu_pct:.1f}%）"
        draw.text((int(cur_x) + 8 * S, yc - 7 * S), tag, fill=(15, 23, 42), font=f_val)
        # 在 HiLift 1.05M 处标出阿姆达尔括号说明
        if ri == 2:
            split_x = int(bx0 + (bx1 - bx0) * (gpu_able / max_s))
            draw.line([(split_x, y_top - 8 * S), (split_x, y_bot + 10 * S)], fill=(213, 94, 0), width=2 * S)
            draw.text((split_x + 8 * S, y_bot + 10 * S), "75.4% 精确谓词/拓扑 CPU 墙 → C++ 核心整体阿姆达尔上限 ≈ 1.23×", fill=(185, 28, 28), font=f_val)

    # 左面板底部迷你图例
    l_leg_y = by1 + 32 * S
    for idx, (_, hx, desc) in enumerate(stage_specs):
        col = idx % 2
        rrow = idx // 2
        xx = lx + 14 * S + col * 340 * S
        yy = l_leg_y + rrow * 20 * S
        draw.rectangle([xx, yy + 2 * S, xx + 14 * S, yy + 14 * S], fill=_hex_rgb(hx), outline=(30, 41, 59), width=1 * S)
        draw.text((xx + 20 * S, yy), desc, fill=(30, 41, 59), font=f_axis)

    # 右面板：NVIDIA Warp RTX 4060 Ti 端到端加速比（三大算子 × 3 规模分组柱状图）
    rx, ry, rw, rh = 728 * S, 72 * S, 696 * S, 456 * S
    draw.rectangle([rx, ry, rx + rw, ry + rh], fill=(248, 250, 252), outline=(203, 213, 225), width=1 * S)
    draw.rectangle([rx, ry, rx + rw, ry + 36 * S], fill=(241, 245, 249), outline=(203, 213, 225), width=1 * S)
    draw.text((rx + 14 * S, ry + 8 * S), "NVIDIA Warp RTX 4060 Ti 端到端加速比（严格含 H2D+LBVH+Kernel+D2H）", fill=(15, 23, 42), font=f_sub)

    ax0, ax1 = rx + 68 * S, rx + rw - 24 * S
    ay0, ay1 = ry + 72 * S, ry + rh - 108 * S
    y_max = 215.0
    for tk in [0, 40, 80, 120, 160, 200]:
        yy = int(ay1 - (ay1 - ay0) * (tk / y_max))
        draw.line([(ax0, yy), (ax1, yy)], fill=(226, 232, 240), width=1 * S)
        lbl = f"{tk}×"
        bb = draw.textbbox((0, 0), lbl, font=f_axis)
        draw.text((ax0 - (bb[2] - bb[0]) - 8 * S, yy - 7 * S), lbl, fill=(71, 85, 105), font=f_axis)
    draw.line([(ax0, ay0), (ax0, ay1)], fill=(100, 116, 139), width=1 * S)
    draw.line([(ax0, ay1), (ax1, ay1)], fill=(100, 116, 139), width=1 * S)

    op_series = [
        ("#0072b2", [float(r["wn_speedup_x"]) for r in rows], [float(r["gpu_wn_e2e_s"]) for r in rows], "广义绕数（vs Warp-CPU，一致率 ≥99.9995%）"),
        ("#009e73", [float(r["ray6_speedup_x"]) for r in rows], [float(r["gpu_ray6_e2e_s"]) for r in rows], "六向射线可见性（vs Warp-CPU，MAE = 0.000）"),
        ("#e69f00", [float(r["bc_vs_vtk_speedup_x"]) for r in rows], [float(r["gpu_bc_e2e_s"]) for r in rows], "表面边界投影（vs VTK CPU，一致率 100.0%）"),
    ]
    x_cats = ["AeroZoo 380k\n（38.2 万输出面）", "HiLift 668k\n（70.0 万输出面）", "HiLift 1.05M\n（111.7 万输出面）"]
    gw = (ax1 - ax0) / 3.0
    bw = int(gw * 0.23)
    gap = int(gw * 0.04)
    for gi in range(3):
        gc = ax0 + (gi + 0.5) * gw
        sx = int(gc - (3 * bw + 2 * gap) / 2.0)
        for si, (hx, spds, gts, _) in enumerate(op_series):
            val = spds[gi]
            gt = gts[gi]
            bx = sx + si * (bw + gap)
            bh = int((ay1 - ay0) * (val / y_max))
            draw.rectangle([bx, ay1 - bh, bx + bw, ay1], fill=_hex_rgb(hx), outline=(15, 23, 42), width=1 * S)
            vtxt = f"{val:.1f}×"
            bb = draw.textbbox((0, 0), vtxt, font=f_val)
            draw.text((bx + (bw - (bb[2] - bb[0])) // 2, ay1 - bh - 34 * S), vtxt, fill=(15, 23, 42), font=f_val)
            ttxt = f"({gt:.2f}s)"
            bb2 = draw.textbbox((0, 0), ttxt, font=f_axis)
            draw.text((bx + (bw - (bb2[2] - bb2[0])) // 2, ay1 - bh - 18 * S), ttxt, fill=(71, 85, 105), font=f_axis)
        for li, ln in enumerate(x_cats[gi].split("\n")):
            bb = draw.textbbox((0, 0), ln, font=f_lbl)
            draw.text((int(gc) - (bb[2] - bb[0]) // 2, ay1 + (8 + li * 17) * S), ln, fill=(15, 23, 42), font=f_lbl)

    r_leg_y = ay1 + 48 * S
    for idx, (hx, _, _, desc) in enumerate(op_series):
        yy = r_leg_y + idx * 19 * S
        draw.rectangle([rx + 24 * S, yy + 2 * S, rx + 38 * S, yy + 14 * S], fill=_hex_rgb(hx), outline=(30, 41, 59), width=1 * S)
        draw.text((rx + 46 * S, yy), desc, fill=(30, 41, 59), font=f_axis)

    # 底部架构裁决总结条
    fy = 540 * S
    draw.rectangle([16 * S, fy, W - 16 * S, H - 14 * S], fill=(241, 245, 249), outline=(203, 213, 225), width=1 * S)
    draw.text(
        (28 * S, fy + 14 * S),
        "架构裁决：C++ 核心保持纯 CPU 零 CUDA 依赖（规避 75.4% 精确谓词/拓扑阿姆达尔瓶颈，保证双平台 CI 零 GPU 依赖）；",
        fill=(15, 23, 42),
        font=f_lbl,
    )
    draw.text(
        (28 * S, fy + 40 * S),
        "下游 Physics-AI 批量绕数、射线与边界投影通过可选纯 Apache-2.0 模块 sharpcellwrap.gpu_accel 提供 20×–175× 端到端 GPU 加速与自动 CPU 回退。",
        fill=(30, 41, 59),
        font=f_leg,
    )

    final_img = img.resize((W // S, H // S), Image.Resampling.LANCZOS)
    out_path = REPO_ROOT / "docs" / "research" / "gpu_acceleration" / "assets" / "gpu_stage_profile_warp_chart.png"
    _save_compressed_png(final_img, out_path, max_kb=780)
    print(f"[FIG] Saved {out_path.relative_to(REPO_ROOT)} ({out_path.stat().st_size // 1024} KB)", flush=True)


def render_ahmed_physics_ai_figure(viz_npz: Path) -> None:
    """渲染全中文 Ahmed-Body 四臂 Physics-AI 三维压力误差云图与定量消融对比图。"""
    import pyvista as pv

    pv.OFF_SCREEN = True
    data = np.load(str(viz_npz))
    verts = np.asarray(data["verts"], dtype=np.float64)
    faces = np.asarray(data["faces"], dtype=np.int32)
    p_gt = np.asarray(data["p_gt"], dtype=np.float32)
    p_dirty = np.asarray(data["arm1_dirty_mesh_p_pred"], dtype=np.float32)
    p_scw = np.asarray(data["arm3_sharpcellwrap_p_pred"], dtype=np.float32)
    err_dirty = np.abs(p_dirty - p_gt)
    err_scw = np.abs(p_scw - p_gt)

    pv_f = np.hstack([np.full((len(faces), 1), 3, dtype=np.int32), faces]).ravel()
    base = pv.PolyData(verts, pv_f)
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    ctr = 0.5 * (lo + hi)
    diag = float(np.linalg.norm(hi - lo))
    # 锁定后斜背关键气动视角（+X 为前鼻，-X 为 22.5° 尖锐后斜背）
    cam_pos = ctr + np.array([-1.05, 0.92, 0.56]) * (1.25 * diag / np.sqrt(1.05**2 + 0.92**2 + 0.56**2))

    def _render_3d_panel(scalars: np.ndarray, cmap: str, clim: tuple[float, float], cbar_title: str) -> Image.Image:
        m = base.copy()
        m.cell_data["val"] = scalars
        pl = _new_studio_plotter((560, 360))
        pl.add_mesh(
            m,
            scalars="val",
            cmap=cmap,
            clim=clim,
            smooth_shading=False,
            ambient=0.30,
            diffuse=0.74,
            specular=0.20,
            show_scalar_bar=False,
        )
        feat = m.extract_feature_edges(feature_angle=25.0, boundary_edges=False, non_manifold_edges=False)
        if feat.n_cells > 0:
            pl.add_mesh(feat, color="#0f172a", line_width=1.2)
        pl.camera_position = [cam_pos.tolist(), ctr.tolist(), [0, 0, 1]]
        pl.camera.zoom(0.96)
        im = Image.fromarray(pl.screenshot(return_img=True))
        pl.close()
        return im

    im_gt = _render_3d_panel(p_gt, "coolwarm", (-1000.0, 800.0), "Pa")
    im_dirty = _render_3d_panel(err_dirty, "inferno_r", (0.0, 500.0), "Pa")
    im_scw = _render_3d_panel(err_scw, "inferno_r", (0.0, 500.0), "Pa")

    # 读取真实消融 CSV 数据
    csv_path = REPO_ROOT / "docs" / "research" / "physics_ai_exit" / "ahmed_ablation_data.csv"
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # 拼装 1720x960 全中文出版级总图（上排 3 张 3D 云图 + 下排 2 张 2x 超采样定量柱图）
    W, H = 1720, 960
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _load_cjk_font(22, bold=True)
    f_sub = _load_cjk_font(15, bold=True)
    f_sm = _load_cjk_font(13, bold=False)
    f_val = _load_cjk_font(13, bold=True)

    draw.rectangle([0, 0, W, 56], fill=(15, 23, 42))
    draw.text(
        (20, 14),
        "Ahmed-Body（Apache-2.0）四臂 Physics-AI 表面压力三维误差云图与 3 随机种子定量消融",
        fill=(255, 255, 255),
        font=f_hdr,
    )

    # 上排 3 张 3D 视图（560x360）
    top_specs = [
        (im_gt, "CFD 地面真值表面压力场 p（Arm 0 上限｜Rel-L2 13.47%）", "coolwarm", "-1000 Pa", "+800 Pa"),
        (im_dirty, "脏网格直接输入绝对压力误差 |Δp|（Arm 1｜Rel-L2 75.53%｜SDF 翻转 6.36%）", "inferno_r", "0 Pa", "≥500 Pa"),
        (im_scw, "SharpCellWrap 保锐边水密包裹绝对误差 |Δp|（Arm 3｜Rel-L2 15.34%｜SDF 翻转 0.10%）", "inferno_r", "0 Pa", "≥500 Pa"),
    ]
    import matplotlib as mpl

    pad = 12
    sub_h = 34
    for i, (im3d, stitle, cname, vlo, vhi) in enumerate(top_specs):
        x0 = pad + i * (560 + pad)
        y0 = 68
        draw.rectangle([x0, y0, x0 + 560, y0 + sub_h], fill=(241, 245, 249), outline=(203, 213, 225), width=1)
        draw.text((x0 + 10, y0 + 7), stitle, fill=(15, 23, 42), font=f_sm)
        canvas.paste(im3d, (x0, y0 + sub_h))
        # 绘制带纯白底衬的清晰迷你色条（杜绝与深色几何边缘重叠）
        cmap_fn = mpl.colormaps[cname]
        cbx0, cby0, cbw, cbh = x0 + 356, y0 + sub_h + 312, 184, 14
        draw.rectangle([cbx0 - 12, cby0 - 6, cbx0 + cbw + 12, cby0 + cbh + 24], fill=(255, 255, 255), outline=(203, 213, 225), width=1)
        for dx in range(cbw):
            r, g, b, _ = cmap_fn(dx / max(cbw - 1, 1))
            draw.line([(cbx0 + dx, cby0), (cbx0 + dx, cby0 + cbh)], fill=(int(r * 255), int(g * 255), int(b * 255)), width=1)
        draw.rectangle([cbx0, cby0, cbx0 + cbw, cby0 + cbh], outline=(15, 23, 42), width=1)
        draw.text((cbx0 - 4, cby0 + 18), vlo, fill=(15, 23, 42), font=f_sm)
        bb = draw.textbbox((0, 0), vhi, font=f_sm)
        draw.text((cbx0 + cbw - (bb[2] - bb[0]) + 4, cby0 + 18), vhi, fill=(15, 23, 42), font=f_sm)
        draw.rectangle([x0, y0, x0 + 560, y0 + sub_h + 360], outline=(203, 213, 225), width=1)

    # 下排 2 张定量柱图（各 842x404）
    by_top = 476
    bh_box = 404
    bw_box = 842
    arm_short = ["Arm 0\n洁净 CFD 上限", "Arm 1\n工业脏网格", "Arm 2\n平滑钝化包壳", "Arm 3\nSharpCellWrap"]
    p_vals = [float(r["p_rel_l2_pct_mean"]) for r in rows]
    p_stds = [float(r["p_rel_l2_pct_std"]) for r in rows]
    w_vals = [float(r["wss_rel_l2_pct_mean"]) for r in rows]
    sdf_vals = [float(r["warp_sdf_flip_pct_mean"]) for r in rows]
    r2_vals = [float(r["fx_r2_mean"]) for r in rows]

    # 下左：表面压力 p 与壁面剪应力 τ_w 相对 L2 误差
    lx = pad
    draw.rectangle([lx, by_top, lx + bw_box, by_top + bh_box], fill=(248, 250, 252), outline=(203, 213, 225), width=1)
    draw.rectangle([lx, by_top, lx + bw_box, by_top + 36], fill=(241, 245, 249), outline=(203, 213, 225), width=1)
    draw.text((lx + 14, by_top + 8), "四臂表面压力 p 与壁面剪应力 τw 相对 L2 误差（%，越低越好｜3 随机种子均值 ± 标准差）", fill=(15, 23, 42), font=f_sub)

    ax0, ax1, ay0, ay1 = lx + 64, lx + bw_box - 24, by_top + 66, by_top + bh_box - 84
    ymax_l = 90.0
    for tk in [0, 20, 40, 60, 80]:
        yy = int(ay1 - (ay1 - ay0) * (tk / ymax_l))
        draw.line([(ax0, yy), (ax1, yy)], fill=(226, 232, 240), width=1)
        lbl = f"{tk}%"
        bb = draw.textbbox((0, 0), lbl, font=f_sm)
        draw.text((ax0 - (bb[2] - bb[0]) - 8, yy - 7), lbl, fill=(71, 85, 105), font=f_sm)
    draw.line([(ax0, ay0), (ax0, ay1)], fill=(100, 116, 139), width=1)
    draw.line([(ax0, ay1), (ax1, ay1)], fill=(100, 116, 139), width=1)

    gw = (ax1 - ax0) / 4.0
    barw = int(gw * 0.30)
    gap = 10
    for gi in range(4):
        gc = ax0 + (gi + 0.5) * gw
        x_p = int(gc - barw - gap / 2)
        x_w = int(gc + gap / 2)
        hp = int((ay1 - ay0) * (p_vals[gi] / ymax_l))
        hw = int((ay1 - ay0) * (w_vals[gi] / ymax_l))
        p_col = "#d55e00" if gi == 1 else ("#009e73" if gi == 3 else "#0072b2")
        draw.rectangle([x_p, ay1 - hp, x_p + barw, ay1], fill=_hex_rgb(p_col), outline=(15, 23, 42), width=1)
        # 误差棒
        y_lo = int(ay1 - (ay1 - ay0) * (max(0.0, p_vals[gi] - p_stds[gi]) / ymax_l))
        y_hi = int(ay1 - (ay1 - ay0) * (min(ymax_l, p_vals[gi] + p_stds[gi]) / ymax_l))
        draw.line([(x_p + barw // 2, y_lo), (x_p + barw // 2, y_hi)], fill=(15, 23, 42), width=2)
        draw.line([(x_p + barw // 2 - 5, y_hi), (x_p + barw // 2 + 5, y_hi)], fill=(15, 23, 42), width=2)
        ptxt = f"{p_vals[gi]:.1f}%"
        bb = draw.textbbox((0, 0), ptxt, font=f_val)
        draw.text((x_p + (barw - (bb[2] - bb[0])) // 2, y_hi - 20), ptxt, fill=(15, 23, 42), font=f_val)

        draw.rectangle([x_w, ay1 - hw, x_w + barw, ay1], fill=_hex_rgb("#56b4e9"), outline=(15, 23, 42), width=1)
        wtxt = f"{w_vals[gi]:.1f}%"
        bb2 = draw.textbbox((0, 0), wtxt, font=f_val)
        draw.text((x_w + (barw - (bb2[2] - bb2[0])) // 2, ay1 - hw - 18), wtxt, fill=(30, 41, 59), font=f_val)

        for li, ln in enumerate(arm_short[gi].split("\n")):
            bb3 = draw.textbbox((0, 0), ln, font=f_val)
            draw.text((int(gc) - (bb3[2] - bb3[0]) // 2, ay1 + 8 + li * 18), ln, fill=(15, 23, 42), font=f_val)

    # 下左图例
    ly_leg = ay1 + 52
    for idx_l, (hx, txt) in enumerate([("#0072b2", "表面压力 p L2（洁净/平滑）"), ("#d55e00", "脏网格 p L2 劣化"), ("#009e73", "SharpCellWrap p L2"), ("#56b4e9", "壁面剪应力 τw L2")]):
        xx = lx + 20 + idx_l * 204
        draw.rectangle([xx, ly_leg + 2, xx + 14, ly_leg + 14], fill=_hex_rgb(hx), outline=(15, 23, 42), width=1)
        draw.text((xx + 20, ly_leg), txt, fill=(30, 41, 59), font=f_sm)

    # 下右：气动阻力积分 R² 与 Warp 伪法向 SDF 静默翻转率
    rx = pad * 2 + bw_box
    draw.rectangle([rx, by_top, rx + bw_box, by_top + bh_box], fill=(248, 250, 252), outline=(203, 213, 225), width=1)
    draw.rectangle([rx, by_top, rx + bw_box, by_top + 36], fill=(241, 245, 249), outline=(203, 213, 225), width=1)
    draw.text((rx + 14, by_top + 8), "气动阻力积分决定系数 R²（越高越好）与 Warp 伪法向 SDF 静默翻转率（标注于顶部）", fill=(15, 23, 42), font=f_sub)

    rax0, rax1, ray0, ray1 = rx + 64, rx + bw_box - 24, by_top + 66, by_top + bh_box - 84
    for tk in [0.0, 0.25, 0.50, 0.75, 1.00]:
        yy = int(ray1 - (ray1 - ray0) * (tk / 1.22))
        draw.line([(rax0, yy), (rax1, yy)], fill=(226, 232, 240), width=1)
        lbl = f"{tk:.2f}"
        bb = draw.textbbox((0, 0), lbl, font=f_sm)
        draw.text((rax0 - (bb[2] - bb[0]) - 8, yy - 7), lbl, fill=(71, 85, 105), font=f_sm)
    draw.line([(rax0, ray0), (rax0, ray1)], fill=(100, 116, 139), width=1)
    draw.line([(rax0, ray1), (rax1, ray1)], fill=(100, 116, 139), width=1)

    rgw = (rax1 - rax0) / 4.0
    rbarw = int(rgw * 0.48)
    for gi in range(4):
        gc = rax0 + (gi + 0.5) * rgw
        bx = int(gc - rbarw / 2)
        hb = int((ray1 - ray0) * (max(0.0, r2_vals[gi]) / 1.22))
        col = "#d55e00" if gi == 1 else ("#009e73" if gi == 3 else ("#e69f00" if gi == 2 else "#0072b2"))
        draw.rectangle([bx, ray1 - hb, bx + rbarw, ray1], fill=_hex_rgb(col), outline=(15, 23, 42), width=1)
        rtxt = f"R² = {r2_vals[gi]:.3f}"
        bb = draw.textbbox((0, 0), rtxt, font=f_val)
        draw.text((int(gc) - (bb[2] - bb[0]) // 2, ray1 - hb - 42), rtxt, fill=(15, 23, 42), font=f_val)
        ftxt = f"SDF翻转 {sdf_vals[gi]:.2f}%"
        fcol = (185, 28, 28) if gi == 1 else (15, 118, 110)
        bb2 = draw.textbbox((0, 0), ftxt, font=f_sm)
        draw.text((int(gc) - (bb2[2] - bb2[0]) // 2, ray1 - hb - 22), ftxt, fill=fcol, font=f_sm)
        for li, ln in enumerate(arm_short[gi].split("\n")):
            bb3 = draw.textbbox((0, 0), ln, font=f_val)
            draw.text((int(gc) - (bb3[2] - bb3[0]) // 2, ray1 + 8 + li * 18), ln, fill=(15, 23, 42), font=f_val)

    draw.text(
        (rx + 20, ray1 + 52),
        "AeroZoo v1.3（CC BY 4.0）16 例 4 折交叉验证补充：持久命名边界将 Cp 误差由 169.4%±34.6% 降至 140.8%±13.5%（方差 -61.1%）",
        fill=(30, 41, 59),
        font=f_sm,
    )

    # 底部总览条
    fy = 892
    draw.rectangle([pad, fy, W - pad, H - 12], fill=(241, 245, 249), outline=(203, 213, 225), width=1)
    draw.text(
        (24, fy + 16),
        "核心实证：脏工业网格引发 6.36% Warp SDF 翻转与 75.5% 压力场崩溃；SharpCellWrap 压降 SDF 翻转 98.5% 至 0.10%、恢复压力误差至 15.34%（领先平滑钝化包壳 9.10 pp、逼近洁净 CFD 上限 1.87 pp）。",
        fill=(15, 23, 42),
        font=f_val,
    )

    out_path = REPO_ROOT / "docs" / "research" / "physics_ai_exit" / "assets" / "ahmed_physics_ai_ablation_3d.png"
    _save_compressed_png(canvas, out_path, max_kb=1100)
    print(f"[FIG] Saved {out_path.relative_to(REPO_ROOT)} ({out_path.stat().st_size // 1024} KB)", flush=True)


def render_vlm_ablation_chart() -> None:
    """绘制全中文开源多视角 VLM（4B/9B/27B）分层消融与 4 层确定性留存门控对比图（直读 CSV）。"""
    csv_path = REPO_ROOT / "docs" / "research" / "wrapper_controls" / "vlm_ablation_data.csv"
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_key = {(r["model_tier"], r["arm"], r["json_order"]): r for r in rows}

    def _pick(tier: str, arm: str, order: str) -> tuple[int, int, int]:
        r = by_key[(tier, arm, order)]
        return int(r["gate_caps_ok"]), int(r["exact_cases"]), int(r["silent_violations"])

    S = 2
    W, H = 1520 * S, 650 * S
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_hdr = _load_cjk_font(20 * S, bold=True)
    f_sub = _load_cjk_font(15 * S, bold=True)
    f_axis = _load_cjk_font(12 * S, bold=False)
    f_val = _load_cjk_font(11 * S, bold=True)
    f_lbl = _load_cjk_font(10 * S, bold=True)
    f_leg = _load_cjk_font(12 * S, bold=False)

    draw.rectangle([0, 0, W, 56 * S], fill=(15, 23, 42))
    draw.text(
        (20 * S, 14 * S),
        "M3 边界语义全谱系分层消融：纯 Apache-2.0 开源 Qwen3.5（4B/9B/27B）与 4 层确定性留存门控实测",
        fill=(255, 255, 255),
        font=f_hdr,
    )

    # 左面板：7 梯队补洞准确率（/30）、场景精准率（/10）与静默违规数
    lx, ly, lw, lh = 16 * S, 72 * S, 868 * S, 464 * S
    draw.rectangle([lx, ly, lx + lw, ly + lh], fill=(248, 250, 252), outline=(203, 213, 225), width=1 * S)
    draw.rectangle([lx, ly, lx + lw, ly + 36 * S], fill=(241, 245, 249), outline=(203, 213, 225), width=1 * S)
    draw.text((lx + 14 * S, ly + 8 * S), "全谱系模型梯队补洞准确率（Track A 30 补洞）与场景精准率（10 场景）", fill=(15, 23, 42), font=f_sub)

    selected = [
        ("纯几何启发\n(无门控)", *_pick("heuristic_0llm", "heuristic_only", "na"), "#d55e00"),
        ("0-LLM快路径\n+4层留存门控", *_pick("fastpath_0llm_gate", "fastpath_gate", "na"), "#56b4e9"),
        ("Qwen3.5-4B\n先结论(8GB)", *_pick("qwen35_4b_nf4", "text_only", "verdict_first"), "#cc79a7"),
        ("Qwen3.5-4B\n先证据(8GB)", *_pick("qwen35_4b_nf4", "text_only", "evidence_first"), "#e69f00"),
        ("Qwen3.5-9B\n先证据(8GB)", *_pick("qwen35_9b_nf4", "text_only", "evidence_first"), "#0072b2"),
        ("Qwen3.5-27B\n先证据(A100)", *_pick("qwen35_27b_nf4", "text_only", "evidence_first"), "#1d4ed8"),
        ("云端前沿参考\n+4层留存门控", *_pick("frontier_closed_ref", "text_only", "evidence_first"), "#009e73"),
    ]
    ax0, ax1, ay0, ay1 = lx + 64 * S, lx + lw - 20 * S, ly + 72 * S, ly + lh - 102 * S
    for tk in [0, 6, 12, 18, 24, 30]:
        yy = int(ay1 - (ay1 - ay0) * (tk / 34.5))
        draw.line([(ax0, yy), (ax1, yy)], fill=(226, 232, 240), width=1 * S)
        lbl = f"{tk}/30"
        bb = draw.textbbox((0, 0), lbl, font=f_axis)
        draw.text((ax0 - (bb[2] - bb[0]) - 8 * S, yy - 7 * S), lbl, fill=(71, 85, 105), font=f_axis)
    draw.line([(ax0, ay0), (ax0, ay1)], fill=(100, 116, 139), width=1 * S)
    draw.line([(ax0, ay1), (ax1, ay1)], fill=(100, 116, 139), width=1 * S)

    gw = (ax1 - ax0) / len(selected)
    bw = int(gw * 0.56)
    for gi, (name, caps, exact, viol, hx) in enumerate(selected):
        gc = ax0 + (gi + 0.5) * gw
        bx = int(gc - bw / 2)
        hb = int((ay1 - ay0) * (caps / 34.5))
        draw.rectangle([bx, ay1 - hb, bx + bw, ay1], fill=_hex_rgb(hx), outline=(15, 23, 42), width=1 * S)
        t1 = f"{caps}/30 ({exact}/10)"
        bb = draw.textbbox((0, 0), t1, font=f_val)
        draw.text((int(gc) - (bb[2] - bb[0]) // 2, ay1 - hb - 36 * S), t1, fill=(15, 23, 42), font=f_val)
        t2 = f"违规 {viol}" if viol > 0 else "0 违规"
        c2 = (185, 28, 28) if viol > 0 else (15, 118, 110)
        bb2 = draw.textbbox((0, 0), t2, font=f_axis)
        draw.text((int(gc) - (bb2[2] - bb2[0]) // 2, ay1 - hb - 18 * S), t2, fill=c2, font=f_axis)
        for li, ln in enumerate(name.split("\n")):
            bb3 = draw.textbbox((0, 0), ln, font=f_lbl)
            draw.text((int(gc) - (bb3[2] - bb3[0]) // 2, ay1 + (10 + li * 16) * S), ln, fill=(15, 23, 42), font=f_lbl)

    draw.text(
        (lx + 18 * S, ay1 + 56 * S),
        "注：纯 Apache-2.0 开源家族随参数规模单调攀升（24→25→27/30，距云端前沿 29/30 仅差 2 补洞），全谱系带门控保持 0 静默违规。",
        fill=(30, 41, 59),
        font=f_axis,
    )

    # 右面板：4B / 9B / 27B 三模型三臂视角消融（text_only vs 4view_ext vs adaptive_6view）
    rx, ry, rw, rh = 900 * S, 72 * S, 604 * S, 464 * S
    draw.rectangle([rx, ry, rx + rw, ry + rh], fill=(248, 250, 252), outline=(203, 213, 225), width=1 * S)
    draw.rectangle([rx, ry, rx + rw, ry + 36 * S], fill=(241, 245, 249), outline=(203, 213, 225), width=1 * S)
    draw.text((rx + 14 * S, ry + 8 * S), "开源 Qwen3.5 三档规模 × 三臂视角消融（先证据后结论）", fill=(15, 23, 42), font=f_sub)

    rax0, rax1, ray0, ray1 = rx + 60 * S, rx + rw - 18 * S, ry + 72 * S, ry + rh - 102 * S
    for tk in [0, 6, 12, 18, 24, 30]:
        yy = int(ray1 - (ray1 - ray0) * (tk / 34.5))
        draw.line([(rax0, yy), (rax1, yy)], fill=(226, 232, 240), width=1 * S)
        lbl = f"{tk}/30"
        bb = draw.textbbox((0, 0), lbl, font=f_axis)
        draw.text((rax0 - (bb[2] - bb[0]) - 8 * S, yy - 7 * S), lbl, fill=(71, 85, 105), font=f_axis)
    draw.line([(rax0, ray0), (rax0, ray1)], fill=(100, 116, 139), width=1 * S)
    draw.line([(rax0, ray1), (rax1, ray1)], fill=(100, 116, 139), width=1 * S)

    arms_keys = ["text_only", "4view_ext", "adaptive_6view"]
    arms_lbl = ["纯文本诊断\ntext_only", "4 视角外景\n4view_ext", "自适应 6 视角剖切\nadaptive_6view"]
    series_spec = [
        ("qwen35_4b_nf4", "#e69f00", "4B (8GB)"),
        ("qwen35_9b_nf4", "#0072b2", "9B (8GB)"),
        ("qwen35_27b_nf4", "#1d4ed8", "27B (A100)"),
    ]
    rgw = (rax1 - rax0) / 3.0
    rbw = int(rgw * 0.24)
    rgap = 6 * S
    for gi, ak in enumerate(arms_keys):
        gc = rax0 + (gi + 0.5) * rgw
        tot_w = 3 * rbw + 2 * rgap
        start_x = int(gc - tot_w / 2)
        for si, (tier, col_hex, _) in enumerate(series_spec):
            val_i = _pick(tier, ak, "evidence_first")[0]
            bx_i = start_x + si * (rbw + rgap)
            bh_i = int((ray1 - ray0) * (val_i / 34.5))
            draw.rectangle([bx_i, ray1 - bh_i, bx_i + rbw, ray1], fill=_hex_rgb(col_hex), outline=(15, 23, 42), width=1 * S)
            vt = f"{val_i}"
            bb = draw.textbbox((0, 0), vt, font=f_val)
            draw.text((bx_i + (rbw - (bb[2] - bb[0])) // 2, ray1 - bh_i - 18 * S), vt, fill=(15, 23, 42), font=f_val)
        for li, ln in enumerate(arms_lbl[gi].split("\n")):
            bb3 = draw.textbbox((0, 0), ln, font=f_lbl)
            draw.text((int(gc) - (bb3[2] - bb3[0]) // 2, ray1 + (10 + li * 16) * S), ln, fill=(15, 23, 42), font=f_lbl)

    for si, (_, col_hex, leg_txt) in enumerate(series_spec):
        lx_i = rx + (20 + si * 188) * S
        draw.rectangle([lx_i, ray1 + 56 * S, lx_i + 14 * S, ray1 + 68 * S], fill=_hex_rgb(col_hex), outline=(15, 23, 42), width=1 * S)
        draw.text((lx_i + 22 * S, ray1 + 54 * S), f"Qwen3.5-{leg_txt}", fill=(30, 41, 59), font=f_axis)

    # 底部工程结论条
    fy = 548 * S
    draw.rectangle([16 * S, fy, W - 16 * S, H - 14 * S], fill=(241, 245, 249), outline=(203, 213, 225), width=1 * S)
    draw.text(
        (28 * S, fy + 14 * S),
        "核心实证：开源 Qwen3.5 跨 4B→9B→27B 单调攀升至 27/30（8/10），且自适应 6 视角剖切使 9B（+1）与 27B（+2，修正 A6_M9 对称面）稳定优于 4 视角外景；",
        fill=(15, 23, 42),
        font=f_val,
    )
    draw.text(
        (28 * S, fy + 40 * S),
        "同时实证即便 27B 在 3,581–5,615 多图 token 下仍会于 A7_M8 触发对抗质量守恒违例，由 4 层确定性留存门控 100% 捕获修复（0 静默违规）。",
        fill=(30, 41, 59),
        font=f_leg,
    )

    final_img = img.resize((W // S, H // S), Image.Resampling.LANCZOS)
    out_path = REPO_ROOT / "docs" / "research" / "wrapper_controls" / "assets" / "vlm_gating_ablation_chart.png"
    _save_compressed_png(final_img, out_path, max_kb=780)
    print(f"[FIG] Saved {out_path.relative_to(REPO_ROOT)} ({out_path.stat().st_size // 1024} KB)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="生成 SharpCellWrap 全部全中文工业级三维与统计视觉证据")
    ap.add_argument("--m1-dir", type=Path, default=None)
    ap.add_argument("--m2-dir", type=Path, default=None)
    ap.add_argument("--mambo-root", type=Path, default=None)
    ap.add_argument("--ahmed-viz-npz", type=Path, default=None, help="Ahmed-Body 3D 误差云图 npz 输入")
    ap.add_argument("--gpu-only", action="store_true", help="仅渲染 GPU 剖析与加速图表")
    ap.add_argument("--vlm-only", action="store_true", help="仅渲染开源 VLM 与留存门控消融图表")
    args = ap.parse_args()

    if args.gpu_only:
        render_gpu_acceleration_chart()
        return 0
    if args.vlm_only:
        render_vlm_ablation_chart()
        return 0
    if args.ahmed_viz_npz is not None:
        render_ahmed_physics_ai_figure(args.ahmed_viz_npz)
        return 0

    if args.m1_dir is not None:
        render_t7_defeature_comparison(args.m1_dir)
    if args.m1_dir is not None and args.mambo_root is not None:
        render_m1_m7_comparison(args.m1_dir, args.mambo_root)
    if args.m2_dir is not None:
        render_hilift_showcase(args.m2_dir)
        render_drivaerml_showcase(args.m2_dir)
    render_mincut_scaling_chart()
    render_gpu_acceleration_chart()
    return 0


if __name__ == "__main__":
    sys.exit(main())
