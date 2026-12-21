"""独立外部 Oracle（PyMeshLab + exact float64）自检套件（职责标签：independent_oracle）。"""

from __future__ import annotations

from pathlib import Path
import struct
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from sharpcellwrap.judge import judge_stl_inproc


def _write_bin_stl(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    v32 = verts.astype(np.float32)
    p0, p1, p2 = v32[faces[:, 0]], v32[faces[:, 1]], v32[faces[:, 2]]
    cr = np.cross(p1 - p0, p2 - p0)
    nl = np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-12)
    dt = np.dtype([("n", "<3f4"), ("v0", "<3f4"), ("v1", "<3f4"), ("v2", "<3f4"), ("attr", "<u2")])
    arr = np.empty(len(faces), dtype=dt)
    arr["n"] = (cr / nl).astype(np.float32)
    arr["v0"], arr["v1"], arr["v2"] = p0, p1, p2
    arr["attr"] = 0
    with open(path, "wb") as f:
        f.write(b"oracle test stl".ljust(80, b"\x00"))
        f.write(struct.pack("<I", len(faces)))
        f.write(arr.tobytes())


def _make_unit_cube() -> tuple[np.ndarray, np.ndarray]:
    verts = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ], dtype=np.float64)
    faces = np.array([
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3],
        [1, 2, 6], [1, 6, 5],
    ], dtype=np.int32)
    return verts, faces


def test_oracle_accepts_clean_watertight_cube(tmp_path: Path) -> None:
    verts, faces = _make_unit_cube()
    stl_path = tmp_path / "clean_cube.stl"
    _write_bin_stl(stl_path, verts, faces)
    res = judge_stl_inproc(str(stl_path))
    assert res["judge_ok"] is True
    assert res["strict_pass"] is True
    assert res["boundary_edges"] == 0
    assert res["non_manifold_edges"] == 0
    assert res["self_intersect_faces"] == 0
    assert abs(res["signed_vol"] - 1.0) < 1e-3


def test_oracle_rejects_known_bad_dirty_mesh(tmp_path: Path) -> None:
    """强制已知坏例自检：含开放边界边与穿插自交的脏网格必须被 Oracle 明确判失败。"""
    verts, faces = _make_unit_cube()
    # 删去顶面制造开放破洞，再插入穿插斜板制造强自交
    open_faces = faces[:-2]
    baffle_v = np.array([
        [-0.2, 0.5, -0.2],
        [1.2, 0.5, -0.2],
        [1.2, 0.5, 1.2],
        [-0.2, 0.5, 1.2],
    ], dtype=np.float64)
    base = len(verts)
    dirty_v = np.vstack([verts, baffle_v])
    dirty_f = np.vstack([open_faces, np.array([[base, base + 1, base + 2], [base, base + 2, base + 3]], dtype=np.int32)])
    stl_path = tmp_path / "known_bad.stl"
    _write_bin_stl(stl_path, dirty_v, dirty_f)

    res = judge_stl_inproc(str(stl_path))
    assert res["judge_ok"] is True
    assert res["strict_pass"] is False
    assert res["boundary_edges"] > 0
    assert res["self_intersect_faces"] > 0
