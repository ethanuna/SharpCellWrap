"""无头 PyVista 多视角 Set-of-Mark (SoM) 开口可视化渲染器（全中文工业级三点照明规范版）。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import numpy as np

# 色盲安全高对比色板（Okabe-Ito 扩展，中文色名）
SOM_PALETTE = [
    ("#d55e00", "朱红"),
    ("#0072b2", "湛蓝"),
    ("#009e73", "青绿"),
    ("#cc79a7", "紫红"),
    ("#e69f00", "暖橙"),
    ("#56b4e9", "天蓝"),
    ("#f0e442", "明黄"),
    ("#332288", "靛蓝"),
]


def _load_cjk_font(size: int, bold: bool = False):
    from PIL import ImageFont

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


def extract_opening_face_masks(wrapped_stl: str, dirty_stl: str, openings: list[dict], min_dist_rel: float = 0.002):
    """将候选开口映射至包裹后网格三角片（完全不接触任何真值标签）。"""
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(wrapped_stl)
    ms.load_new_mesh(dirty_stl)
    m0 = ms.mesh(0)
    verts = np.asarray(m0.vertex_matrix(), dtype=np.float64)
    faces = np.asarray(m0.face_matrix(), dtype=np.int32)
    diag = float(m0.bounding_box().diagonal())
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    span = np.maximum(hi - lo, 1e-9)

    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    ctrs = (p0 + p1 + p2) / 3.0
    areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)

    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=ctrs), "ctrs")
    ms.compute_scalar_by_distance_from_another_mesh_per_vertex(
        measuremesh=2, refmesh=1, signeddist=False, maxdist=pymeshlab.PercentageValue(50.0)
    )
    dists = ms.mesh(2).vertex_scalar_array()
    m_idx = np.where(dists > min_dist_rel * diag)[0]

    e2f: dict[tuple[int, int], list[int]] = {}
    for fi in m_idx:
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            ek = (u, v) if u < v else (v, u)
            e2f.setdefault(ek, []).append(int(fi))
    adj: dict[int, set[int]] = {int(fi): set() for fi in m_idx}
    for fl in e2f.values():
        if len(fl) == 2:
            adj[fl[0]].add(fl[1])
            adj[fl[1]].add(fl[0])

    seen: set[int] = set()
    comps = []
    for fi in m_idx:
        fi = int(fi)
        if fi in seen:
            continue
        comp, q = [], [fi]
        seen.add(fi)
        while q:
            u = q.pop()
            comp.append(u)
            for nb in adj[u]:
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        a_sum = float(areas[comp].sum())
        ctr = (ctrs[comp] * areas[comp, None]).sum(axis=0) / max(a_sum, 1e-12)
        rel = (ctr - lo) / span
        comps.append((comp, ctr, rel, a_sum))

    op_map = {}
    used: set[int] = set()
    for op in openings:
        oid = op["opening_id"]
        target_rel = np.asarray(op["rel_pos"], dtype=np.float64)
        best_i, best_d = None, 1e18
        for i, (_, _, rel, _) in enumerate(comps):
            if i in used:
                continue
            d = float(np.linalg.norm(rel - target_rel))
            if d < best_d:
                best_d, best_i = d, i
        if best_i is not None:
            used.add(best_i)
            op_map[oid] = {"faces": comps[best_i][0], "centroid": comps[best_i][1]}
    return verts, faces, op_map


def _setup_studio_lights(pl) -> None:
    import pyvista as pv

    pl.remove_all_lights()
    key = pv.Light(light_type="camera light", color="white", intensity=0.92)
    key.set_direction_angle(32, 28)
    fill = pv.Light(light_type="camera light", color="#e0f2fe", intensity=0.48)
    fill.set_direction_angle(-18, -52)
    rim = pv.Light(light_type="camera light", color="#f1f5f9", intensity=0.42)
    rim.set_direction_angle(40, 145)
    pl.add_light(key)
    pl.add_light(fill)
    pl.add_light(rim)
    try:
        pl.enable_anti_aliasing("msaa")
    except Exception:
        pass


def render_som_multiview(wrapped_stl: str, dirty_stl: str, openings: list[dict], out_png: str, title: str = ""):
    """渲染全中文工业级四视角 Set-of-Mark（SoM）开口视觉标注图。"""
    import pyvista as pv
    from PIL import Image, ImageDraw

    pv.OFF_SCREEN = True
    verts, faces, op_map = extract_opening_face_masks(wrapped_stl, dirty_stl, openings)

    pv_faces = np.hstack([np.full((len(faces), 1), 3, dtype=np.int32), faces]).ravel()
    base_mesh = pv.PolyData(verts, pv_faces)
    bounds = base_mesh.bounds
    center = np.array([(bounds[0] + bounds[1]) * 0.5, (bounds[2] + bounds[3]) * 0.5, (bounds[4] + bounds[5]) * 0.5])
    diag = float(np.linalg.norm([bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4]]))
    dist = 1.72 * max(diag, 1e-3)

    views = [
        ("视角 1：前等轴测（+X, +Y, +Z）— 进气口与腔体全貌", center + np.array([1.0, 0.95, 0.72]) * (dist / np.sqrt(2.42)), (0, 0, 1)),
        ("视角 2：背等轴测（-X, -Y, +Z）— 背面壁厚与支路开口", center + np.array([-1.0, -0.95, 0.72]) * (dist / np.sqrt(2.42)), (0, 0, 1)),
        ("视角 3：进气侧视（+X, +0.35Y, -0.35Z）— 流道截面透视", center + np.array([1.0, 0.35, -0.35]) * (dist / np.sqrt(1.245)), (0, 0, 1)),
        ("视角 4：底部仰视（+X, -Y, -Z）— 底部狭缝与出口朝向", center + np.array([0.85, -0.85, -0.65]) * (dist / np.sqrt(1.8675)), (0, 0, 1)),
    ]

    cap_meshes = []
    legend_entries = []
    for idx, op in enumerate(openings):
        oid = op["opening_id"]
        hex_col, col_name = SOM_PALETTE[idx % len(SOM_PALETTE)]
        legend_entries.append((oid, hex_col, col_name, op.get("area_pct", 0.0), op.get("planarity", 0.0), op.get("mean_normal", [0, 0, 0])))
        if oid in op_map and len(op_map[oid]["faces"]) > 0:
            sub_f = faces[op_map[oid]["faces"]]
            sub_pv_f = np.hstack([np.full((len(sub_f), 1), 3, dtype=np.int32), sub_f]).ravel()
            sub_m = pv.PolyData(verts, sub_pv_f)
            cap_meshes.append((oid, sub_m, hex_col, op_map[oid]["centroid"], np.asarray(op["mean_normal"], dtype=np.float64)))

    tile_w, tile_h = 720, 480
    tiles = []
    for _, cam_pos, up_vec in views:
        pl = pv.Plotter(off_screen=True, window_size=(tile_w, tile_h), lighting="none")
        pl.set_background("#f8fafc")
        _setup_studio_lights(pl)
        # 宿主半透明立体壳 + 细腻浅灰三角线框 + 深灰尖锐折边
        pl.add_mesh(
            base_mesh,
            color="#cbd5e1",
            opacity=0.28,
            show_edges=True,
            edge_color="#94a3b8",
            line_width=0.35,
            diffuse=0.72,
            specular=0.28,
            specular_power=24,
        )
        feat = base_mesh.extract_feature_edges(feature_angle=28.0, boundary_edges=False, non_manifold_edges=False)
        if feat.n_cells > 0:
            pl.add_mesh(feat, color="#334155", line_width=1.6)

        pts_lbl = []
        txt_lbl = []
        for oid, sub_m, hex_col, ctr, nrm in cap_meshes:
            pl.add_mesh(
                sub_m,
                color=hex_col,
                opacity=0.96,
                ambient=0.32,
                diffuse=0.72,
                specular=0.22,
                show_edges=True,
                edge_color="#0f172a",
                line_width=0.9,
            )
            pts_lbl.append(ctr + nrm * (0.048 * diag))
            txt_lbl.append(oid)

        if pts_lbl:
            pl.add_point_labels(
                np.asarray(pts_lbl),
                txt_lbl,
                font_size=16,
                bold=True,
                text_color="white",
                shape_color="#0f172a",
                shape_opacity=0.90,
                point_size=5,
                point_color="#0f172a",
                always_visible=True,
            )
        pl.add_axes(line_width=3, labels_off=False)
        pl.camera_position = [cam_pos.tolist(), center.tolist(), list(up_vec)]
        img = pl.screenshot(return_img=True)
        pl.close()
        tiles.append(Image.fromarray(img))

    header_h = 50
    sub_h = 34
    pad = 12
    footer_h = 44 + 28 * ((len(legend_entries) + 1) // 2) + 28
    canvas_w = pad * 3 + tile_w * 2
    canvas_h = header_h + pad * 3 + (sub_h + tile_h) * 2 + footer_h
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    font_hdr = _load_cjk_font(20, bold=True)
    font_sub = _load_cjk_font(15, bold=True)
    font_leg_hdr = _load_cjk_font(15, bold=True)
    font_leg = _load_cjk_font(14, bold=False)

    hdr_text = title or f"SharpCellWrap 四视角 Set-of-Mark（SoM）多开口视觉标注图（共 {len(openings)} 个候选补洞）"
    draw.rectangle([0, 0, canvas_w, header_h], fill=(15, 23, 42))
    draw.text((18, 12), hdr_text, fill=(255, 255, 255), font=font_hdr)

    positions = [
        (pad, header_h + pad),
        (pad * 2 + tile_w, header_h + pad),
        (pad, header_h + pad * 2 + sub_h + tile_h),
        (pad * 2 + tile_w, header_h + pad * 2 + sub_h + tile_h),
    ]
    for idx, (vx, vy) in enumerate(positions):
        draw.rectangle([vx, vy, vx + tile_w, vy + sub_h], fill=(241, 245, 249), outline=(203, 213, 225), width=1)
        draw.text((vx + 12, vy + 7), views[idx][0], fill=(15, 23, 42), font=font_sub)
        canvas.paste(tiles[idx], (vx, vy + sub_h))
        draw.rectangle([vx, vy, vx + tile_w, vy + sub_h + tile_h], outline=(203, 213, 225), width=1)

    y0 = header_h + pad * 3 + (sub_h + tile_h) * 2
    draw.rectangle([pad, y0, canvas_w - pad, canvas_h - pad], fill=(248, 250, 252), outline=(203, 213, 225), width=1)
    draw.text(
        (pad + 14, y0 + 10),
        "候选开口色标图例（颜色 → 补洞编号｜面积占比｜平面度｜平均法向）｜ 宿主半透明网格叠加尖锐折边与三角线框",
        fill=(15, 23, 42),
        font=font_leg_hdr,
    )
    col_x = [pad + 18, pad + 18 + (canvas_w - 2 * pad) // 2]
    for i, (oid, hex_col, col_name, apct, plan, nrm) in enumerate(legend_entries):
        rx = col_x[i % 2]
        ry = y0 + 40 + (i // 2) * 28
        rgb = tuple(int(hex_col[j:j + 2], 16) for j in (1, 3, 5))
        draw.rectangle([rx, ry + 3, rx + 20, ry + 19], fill=rgb, outline=(15, 23, 42), width=1)
        lbl = f"{oid}（{col_name}）：面积占比 {apct:.2f}% ｜ 平面度 {plan:.3f} ｜ 平均法向 [{nrm[0]:+.2f}, {nrm[1]:+.2f}, {nrm[2]:+.2f}]"
        draw.text((rx + 28, ry), lbl, fill=(30, 41, 59), font=font_leg)

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    canvas.save(out_png, format="PNG", optimize=True)
    if Path(out_png).stat().st_size > 780 * 1024:
        canvas.convert("P", palette=Image.ADAPTIVE, colors=256).save(out_png, format="PNG", optimize=True)
    return out_png, legend_entries


def should_trigger_adaptive_cutaway(
    openings: list[dict],
    exterior_visibility: dict[str, float] | None = None,
    planarity_thresh: float = 0.85,
    vis_thresh: float = 0.25,
) -> tuple[bool, list[str], list[str]]:
    """通用几何可读性触发器：任一开口非平面度低于阈值或四外视图可见率过低时自动触发正交剖切视角。"""
    nonplanar = [op["opening_id"] for op in openings if float(op.get("planarity", 1.0)) < planarity_thresh]
    low_vis = [
        oid for oid, v in (exterior_visibility or {}).items() if float(v) < vis_thresh
    ]
    return bool(nonplanar or low_vis), low_vis, nonplanar


def select_profile_axis(openings: list[dict]) -> int:
    """按候选开口法向绝对投影均值最小的坐标轴自动选定无透视畸变的正交侧轮廓/剖切观察轴。"""
    if not openings:
        return 1
    normals = np.array([op.get("mean_normal", [0.0, 0.0, 1.0]) for op in openings], dtype=np.float64)
    return int(np.argmin(np.abs(normals).mean(axis=0)))


def _compute_view_visibility(base_mesh, cap_meshes, cam_pos, center, up_vec) -> dict[str, float]:
    """用离屏纯色 ID 缓冲估计各候选开口在给定视角下的可见像素占比。"""
    import pyvista as pv

    pl = pv.Plotter(off_screen=True, window_size=(256, 256), lighting="none")
    pl.set_background("#ffffff")
    pl.add_mesh(base_mesh, color="#010101", opacity=1.0, lighting=False)
    id_colors = {}
    for i, (oid, sub_m, _, _, _) in enumerate(cap_meshes):
        c = ((i * 53 + 40) % 240, (i * 97 + 60) % 240, (i * 151 + 80) % 240)
        id_colors[oid] = c
        pl.add_mesh(sub_m, color=[x / 255.0 for x in c], opacity=1.0, lighting=False)
    pl.camera_position = [cam_pos.tolist(), center.tolist(), list(up_vec)]
    img_occ = pl.screenshot(return_img=True)
    pl.close()

    vis = {}
    for oid, sub_m, _, _, _ in cap_meshes:
        c = np.array(id_colors[oid], dtype=np.int32)
        occ_px = int(np.all(np.abs(img_occ.astype(np.int32) - c[None, None, :]) <= 8, axis=-1).sum())
        pl2 = pv.Plotter(off_screen=True, window_size=(256, 256), lighting="none")
        pl2.set_background("#ffffff")
        pl2.add_mesh(sub_m, color=[x / 255.0 for x in c], opacity=1.0, lighting=False)
        pl2.camera_position = [cam_pos.tolist(), center.tolist(), list(up_vec)]
        img_unocc = pl2.screenshot(return_img=True)
        pl2.close()
        unocc_px = int(np.all(np.abs(img_unocc.astype(np.int32) - c[None, None, :]) <= 8, axis=-1).sum())
        vis[oid] = min(1.0, occ_px / unocc_px) if unocc_px > 12 else 0.0
    return vis


def render_adaptive_som_multiview(
    wrapped_stl: str,
    dirty_stl: str,
    openings: list[dict],
    out_dir: str,
    case_id: str = "case",
    title: str = "",
    view_res: int = 768,
) -> dict:
    """渲染通用遮挡/非平面触发自适应 4/6 视角 Set-of-Mark（叠加外法向箭头与半剖切视图）。"""
    import pyvista as pv
    from PIL import Image, ImageDraw

    pv.OFF_SCREEN = True
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    verts, faces, op_map = extract_opening_face_masks(wrapped_stl, dirty_stl, openings)

    pv_faces = np.hstack([np.full((len(faces), 1), 3, dtype=np.int32), faces]).ravel()
    base_mesh = pv.PolyData(verts, pv_faces)
    bounds = base_mesh.bounds
    lo = np.array([bounds[0], bounds[2], bounds[4]], dtype=np.float64)
    hi = np.array([bounds[1], bounds[3], bounds[5]], dtype=np.float64)
    center = 0.5 * (lo + hi)
    diag = float(np.linalg.norm(np.maximum(hi - lo, 1e-6)))
    dist = 2.08 * max(diag, 1e-3)

    cap_meshes = []
    legend_entries = []
    for idx, op in enumerate(openings):
        oid = op["opening_id"]
        hex_col, col_name = SOM_PALETTE[idx % len(SOM_PALETTE)]
        legend_entries.append((oid, hex_col, col_name, op.get("area_pct", 0.0), op.get("planarity", 0.0), op.get("mean_normal", [0, 0, 0])))
        if oid in op_map and len(op_map[oid]["faces"]) > 0:
            sub_f = faces[op_map[oid]["faces"]]
            sub_pv_f = np.hstack([np.full((len(sub_f), 1), 3, dtype=np.int32), sub_f]).ravel()
            sub_m = pv.PolyData(verts, sub_pv_f)
            cap_meshes.append((oid, sub_m, hex_col, op_map[oid]["centroid"], np.asarray(op["mean_normal"], dtype=np.float64)))

    ext_views = [
        ("v1_front_iso", "视角 1：前等轴测（+X, +Y, +Z）", center + np.array([1.0, 0.95, 0.72]) * (dist / np.sqrt(2.42)), (0, 0, 1), False, None),
        ("v2_back_iso", "视角 2：背等轴测（-X, -Y, +Z）", center + np.array([-1.0, -0.95, 0.72]) * (dist / np.sqrt(2.42)), (0, 0, 1), False, None),
        ("v3_side_oblique", "视角 3：前侧斜视（+X, +0.35Y, -0.35Z）", center + np.array([1.0, 0.35, -0.35]) * (dist / np.sqrt(1.245)), (0, 0, 1), False, None),
        ("v4_bottom_iso", "视角 4：底部仰视（+X, -Y, -Z）", center + np.array([0.85, -0.85, -0.65]) * (dist / np.sqrt(1.8675)), (0, 0, 1), False, None),
    ]

    max_vis = {op["opening_id"]: 0.0 for op in openings}
    for _, _, cam_pos, up_vec, _, _ in ext_views:
        vis = _compute_view_visibility(base_mesh, cap_meshes, cam_pos, center, up_vec)
        for oid, v in vis.items():
            max_vis[oid] = max(max_vis[oid], v)

    trigger_cutaway, low_vis_ids, nonplanar_ids = should_trigger_adaptive_cutaway(openings, max_vis)
    all_views = list(ext_views)
    if trigger_cutaway:
        profile_axis = select_profile_axis(openings)
        axis_names = ["X", "Y", "Z"]
        axis_vec = np.zeros(3, dtype=np.float64)
        axis_vec[profile_axis] = 1.0
        up_profile = (0, 0, 1) if profile_axis != 2 else (0, 1, 0)
        focus_ids = set(low_vis_ids + nonplanar_ids)
        focus_ctrs = [op_map[op["opening_id"]]["centroid"] for op in openings if op["opening_id"] in focus_ids and op["opening_id"] in op_map]
        slice_origin = np.mean(focus_ctrs, axis=0) if focus_ctrs else center
        all_views.append((
            "v5_ortho_profile",
            f"视角 5：自适应正交侧轮廓（+{axis_names[profile_axis]} 方向无透视畸变）",
            center + axis_vec * (dist * 1.15),
            up_profile,
            True,
            None,
        ))
        all_views.append((
            "v6_axial_cutaway",
            f"视角 6：自适应半剖切透视（沿 {axis_names[profile_axis]} 轴剖开外部壳体）",
            center + axis_vec * (dist * 1.05),
            up_profile,
            True,
            (axis_vec, slice_origin),
        ))

    view_records = []
    tiles = []
    arrow_len = 0.14 * diag
    for tag, label, cam_pos, up_vec, use_ortho, clip_spec in all_views:
        pl = pv.Plotter(off_screen=True, window_size=(view_res, view_res), lighting="none")
        pl.set_background("#f8fafc")
        _setup_studio_lights(pl)

        host_to_draw = base_mesh
        host_opacity = 0.28
        if clip_spec is not None:
            clip_normal, clip_origin = clip_spec
            host_to_draw = base_mesh.clip(normal=clip_normal.tolist(), origin=clip_origin.tolist(), invert=True)
            host_opacity = 0.45

        if host_to_draw.n_cells > 0:
            pl.add_mesh(
                host_to_draw,
                color="#cbd5e1",
                opacity=host_opacity,
                show_edges=True,
                edge_color="#94a3b8",
                line_width=0.35,
                diffuse=0.72,
                specular=0.28,
                specular_power=24,
            )
            feat = host_to_draw.extract_feature_edges(feature_angle=28.0, boundary_edges=False, non_manifold_edges=False)
            if feat.n_cells > 0:
                pl.add_mesh(feat, color="#334155", line_width=1.8)

        pts_lbl, txt_lbl = [], []
        for oid, sub_m, hex_col, ctr, nrm in cap_meshes:
            pl.add_mesh(
                sub_m,
                color=hex_col,
                opacity=0.96,
                ambient=0.32,
                diffuse=0.72,
                specular=0.22,
                show_edges=True,
                edge_color="#0f172a",
                line_width=1.0,
            )
            n_norm = float(np.linalg.norm(nrm))
            if n_norm > 1e-6:
                u_n = nrm / n_norm
                arr = pv.Arrow(start=ctr.tolist(), direction=u_n.tolist(), scale=arrow_len, tip_radius=0.14, shaft_radius=0.055)
                pl.add_mesh(arr, color=hex_col, opacity=0.95, ambient=0.35, diffuse=0.7)
                pts_lbl.append(ctr + u_n * (arrow_len * 1.15))
            else:
                pts_lbl.append(ctr)
            txt_lbl.append(oid)

        if pts_lbl:
            pl.add_point_labels(
                np.asarray(pts_lbl),
                txt_lbl,
                font_size=18,
                bold=True,
                text_color="white",
                shape_color="#0f172a",
                shape_opacity=0.92,
                point_size=5,
                point_color="#0f172a",
                always_visible=True,
            )
        pl.add_axes(line_width=3, labels_off=False)
        pl.camera_position = [cam_pos.tolist(), center.tolist(), list(up_vec)]
        if use_ortho:
            pl.camera.parallel_projection = True
            pl.reset_camera_clipping_range()
            pl.camera.parallel_scale = 0.72 * diag
        im = Image.fromarray(pl.screenshot(return_img=True))
        pl.close()

        draw_single = ImageDraw.Draw(im)
        f_top = _load_cjk_font(18, bold=True)
        draw_single.rectangle([0, 0, view_res, 34], fill=(15, 23, 42))
        draw_single.text((12, 6), f"{case_id} | {label}", fill=(255, 255, 255), font=f_top)
        out_single = out_root / f"{tag}.png"
        im.save(out_single, format="PNG", optimize=True)
        view_records.append({"tag": tag, "label": label, "path": str(out_single), "is_cutaway": tag in ("v5_ortho_profile", "v6_axial_cutaway")})
        tiles.append((label, im))

    cols = 3 if len(tiles) == 6 else 2
    rows = 2
    tw, th = 512, 512
    pad, header_h = 10, 48
    footer_h = 44 + 26 * ((len(legend_entries) + 1) // 2) + 20
    cw = pad * (cols + 1) + tw * cols
    ch = header_h + pad * (rows + 1) + th * rows + footer_h
    canvas = Image.new("RGB", (cw, ch), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _load_cjk_font(20, bold=True)
    f_leg_h = _load_cjk_font(14, bold=True)
    f_leg = _load_cjk_font(13, bold=False)

    draw.rectangle([0, 0, cw, header_h], fill=(15, 23, 42))
    mode_txt = "自适应 6 视角（含正交侧轮廓与半剖切）" if trigger_cutaway else "标准 4 视角外景"
    hdr_txt = title or f"{case_id}：{mode_txt} Set-of-Mark 与外法向箭头标注"
    draw.text((16, 11), hdr_txt, fill=(255, 255, 255), font=f_hdr)

    for idx, (_, im) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x = pad + c * (tw + pad)
        y = header_h + pad + r * (th + pad)
        canvas.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (x, y))
        draw.rectangle([x, y, x + tw, y + th], outline=(203, 213, 225), width=1)

    y0 = header_h + pad * (rows + 1) + th * rows
    draw.rectangle([pad, y0, cw - pad, ch - pad], fill=(248, 250, 252), outline=(203, 213, 225), width=1)
    draw.text(
        (pad + 12, y0 + 10),
        "候选开口色标与外法向箭头图例（箭头方向为外法向）｜ 触发自适应剖切条件：可见率 < 0.25 或平面度 < 0.85",
        fill=(15, 23, 42),
        font=f_leg_h,
    )
    col_x = [pad + 14, pad + 14 + (cw - 2 * pad) // 2]
    for i, (oid, hex_col, col_name, apct, plan, nrm) in enumerate(legend_entries):
        rx = col_x[i % 2]
        ry = y0 + 38 + (i // 2) * 26
        rgb = tuple(int(hex_col[j:j + 2], 16) for j in (1, 3, 5))
        draw.rectangle([rx, ry + 3, rx + 18, ry + 17], fill=rgb, outline=(15, 23, 42), width=1)
        vis_v = max_vis.get(oid, 0.0)
        lbl = f"{oid}（{col_name}）：面积 {apct:.2f}% ｜ 平面度 {plan:.3f} ｜ 外景可见率 {vis_v:.2f} ｜ 法向 [{nrm[0]:+.2f},{nrm[1]:+.2f},{nrm[2]:+.2f}]"
        draw.text((rx + 24, ry), lbl, fill=(30, 41, 59), font=f_leg)

    sheet_path = out_root / f"{case_id}_adaptive_som_sheet.png"
    canvas.save(sheet_path, format="PNG", optimize=True)
    if sheet_path.stat().st_size > 1100 * 1024:
        canvas.convert("P", palette=Image.ADAPTIVE, colors=256).save(sheet_path, format="PNG", optimize=True)

    return {
        "case_id": case_id,
        "adaptive_cutaway_triggered": trigger_cutaway,
        "low_vis_openings": low_vis_ids,
        "nonplanar_openings": nonplanar_ids,
        "exterior_max_visibility": {k: round(v, 3) for k, v in max_vis.items()},
        "views": view_records,
        "composite_sheet": str(sheet_path),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wrapped", required=True)
    ap.add_argument("--dirty", required=True)
    ap.add_argument("--openings-json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    cli_args = ap.parse_args()
    with open(cli_args.openings_json, encoding="utf-8") as f:
        ops = json.load(f)
    render_som_multiview(cli_args.wrapped, cli_args.dirty, ops, cli_args.out, cli_args.title)
