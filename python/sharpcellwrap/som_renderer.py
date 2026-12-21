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
