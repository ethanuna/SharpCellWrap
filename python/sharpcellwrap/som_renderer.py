"""无头 PyVista 多视角 Set-of-Mark (SoM) 开口可视化渲染器。"""

from __future__ import annotations

import argparse
import json
import os
import numpy as np

# 色盲安全高对比色板（Okabe-Ito 扩展）
SOM_PALETTE = [
    ("#d55e00", "Vermilion"),
    ("#0072b2", "Blue"),
    ("#009e73", "BluishGreen"),
    ("#cc79a7", "ReddishPurple"),
    ("#e69f00", "Orange"),
    ("#56b4e9", "SkyBlue"),
    ("#f0e442", "Yellow"),
    ("#332288", "Indigo"),
]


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


def render_som_multiview(wrapped_stl: str, dirty_stl: str, openings: list[dict], out_png: str, title: str = ""):
    """渲染四视角 Set-of-Mark 合成图（符合图示与视觉证据规范）。"""
    import pyvista as pv
    from PIL import Image, ImageDraw, ImageFont

    pv.OFF_SCREEN = True
    verts, faces, op_map = extract_opening_face_masks(wrapped_stl, dirty_stl, openings)

    pv_faces = np.hstack([np.full((len(faces), 1), 3, dtype=np.int32), faces]).ravel()
    base_mesh = pv.PolyData(verts, pv_faces)
    bounds = base_mesh.bounds
    center = np.array([(bounds[0] + bounds[1]) * 0.5, (bounds[2] + bounds[3]) * 0.5, (bounds[4] + bounds[5]) * 0.5])
    diag = float(np.linalg.norm([bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4]]))
    dist = 1.95 * max(diag, 1e-3)

    views = [
        ("View 1: Isometric (+X, +Y, +Z)", center + np.array([1.0, 0.95, 0.75]) * (dist / np.sqrt(2.47)), (0, 0, 1)),
        ("View 2: Opposite (-X, -Y, +Z)", center + np.array([-1.0, -0.95, 0.75]) * (dist / np.sqrt(2.47)), (0, 0, 1)),
        ("View 3: Intake Side (+X, +0.35Y, -0.35Z)", center + np.array([1.0, 0.35, -0.35]) * (dist / np.sqrt(1.245)), (0, 0, 1)),
        ("View 4: Underside (+X, -Y, -Z)", center + np.array([0.85, -0.85, -0.65]) * (dist / np.sqrt(1.8675)), (0, 0, 1)),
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

    tile_w, tile_h = 680, 500
    tiles = []
    for v_title, cam_pos, up_vec in views:
        pl = pv.Plotter(off_screen=True, window_size=(tile_w, tile_h))
        pl.set_background("white")
        pl.add_mesh(base_mesh, color="#cbd5e1", opacity=0.30, show_edges=False, smooth_shading=False)
        feat = base_mesh.extract_feature_edges(feature_angle=30.0, boundary_edges=False, non_manifold_edges=False)
        if feat.n_cells > 0:
            pl.add_mesh(feat, color="#475569", line_width=1.4)

        pts_lbl = []
        txt_lbl = []
        for oid, sub_m, hex_col, ctr, nrm in cap_meshes:
            pl.add_mesh(sub_m, color=hex_col, opacity=1.0, ambient=0.45, diffuse=0.55, show_edges=True, edge_color="#0f172a", line_width=0.8)
            pts_lbl.append(ctr + nrm * (0.045 * diag))
            txt_lbl.append(oid)

        if pts_lbl:
            pl.add_point_labels(
                np.asarray(pts_lbl),
                txt_lbl,
                font_size=16,
                bold=True,
                text_color="white",
                shape_color="#111827",
                shape_opacity=0.88,
                point_size=5,
                point_color="black",
                always_visible=True,
            )
        pl.add_axes(line_width=3, labels_off=False)
        pl.add_text(v_title, position="upper_left", font_size=10, color="black")
        pl.camera_position = [cam_pos.tolist(), center.tolist(), list(up_vec)]
        img = pl.screenshot(return_img=True)
        pl.close()
        tiles.append(Image.fromarray(img))

    header_h = 42
    footer_h = 32 + 24 * max(1, len(legend_entries))
    canvas = Image.new("RGB", (tile_w * 2, header_h + tile_h * 2 + footer_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        font_hdr = ImageFont.truetype("arialbd.ttf", 18)
        font_leg = ImageFont.truetype("arial.ttf", 15)
    except Exception:
        font_hdr = ImageFont.load_default()
        font_leg = ImageFont.load_default()

    hdr_text = title or f"SharpCellWrap Multi-View Set-of-Mark (SoM) - {len(openings)} Candidate Openings"
    draw.rectangle([0, 0, tile_w * 2, header_h], fill=(30, 41, 59))
    draw.text((14, 10), hdr_text, fill=(255, 255, 255), font=font_hdr)

    canvas.paste(tiles[0], (0, header_h))
    canvas.paste(tiles[1], (tile_w, header_h))
    canvas.paste(tiles[2], (0, header_h + tile_h))
    canvas.paste(tiles[3], (tile_w, header_h + tile_h))

    draw.line([(tile_w, header_h), (tile_w, header_h + tile_h * 2)], fill=(203, 213, 225), width=2)
    draw.line([(0, header_h + tile_h), (tile_w * 2, header_h + tile_h)], fill=(203, 213, 225), width=2)

    y0 = header_h + tile_h * 2 + 8
    draw.text((14, y0), "Opening Legend (Color -> opening_id | area% | planarity | mean_normal):", fill=(15, 23, 42), font=font_leg)
    y0 += 24
    for oid, hex_col, col_name, apct, plan, nrm in legend_entries:
        rgb = tuple(int(hex_col[i:i + 2], 16) for i in (1, 3, 5))
        draw.rectangle([18, y0 + 2, 40, y0 + 18], fill=rgb, outline=(0, 0, 0))
        lbl = f"{oid} ({col_name}): area={apct:.2f}% | planarity={plan:.3f} | normal=[{nrm[0]:+.2f}, {nrm[1]:+.2f}, {nrm[2]:+.2f}]"
        draw.text((48, y0 + 1), lbl, fill=(30, 41, 59), font=font_leg)
        y0 += 23

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    canvas.save(out_png, optimize=True)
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
