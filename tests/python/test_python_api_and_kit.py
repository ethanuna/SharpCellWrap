"""SharpCellWrap Python 零拷贝扩展、下游契约与 4 层留存门控测试（职责标签：python_binding / downstream_contract）。"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import sharpcellwrap
from sharpcellwrap.retention_gate import (
    repair_track_a,
    retention_gate_track_a,
    should_route_to_vlm,
    solve_0llm_fastpath,
)


def _make_dirty_open_cube(divs: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    pids: list[int] = []

    def add_face(axis: int, sign_val: float, pid: int, drop_hole: bool) -> None:
        base = len(verts)
        for i in range(divs + 1):
            for j in range(divs + 1):
                u = -0.5 + i / divs
                v = -0.5 + j / divs
                p = [0.0, 0.0, 0.0]
                p[axis] = sign_val * 0.5
                p[(axis + 1) % 3] = u
                p[(axis + 2) % 3] = v
                verts.append(p)
        for i in range(divs):
            for j in range(divs):
                if drop_hole and 1 <= i <= divs - 2 and 1 <= j <= divs - 2:
                    continue
                a = base + i * (divs + 1) + j
                b = base + (i + 1) * (divs + 1) + j
                c = base + (i + 1) * (divs + 1) + (j + 1)
                d = base + i * (divs + 1) + (j + 1)
                n_out = np.zeros(3)
                n_out[axis] = sign_val
                pa, pb, pc = np.array(verts[a]), np.array(verts[b]), np.array(verts[c])
                if float(np.dot(np.cross(pb - pa, pc - pa), n_out)) > 0.0:
                    faces.append([a, b, c])
                    faces.append([a, c, d])
                else:
                    faces.append([a, c, b])
                    faces.append([a, d, c])
                pids.extend([pid, pid])

    add_face(2, -1.0, 0, False)
    add_face(1, -1.0, 1, False)
    add_face(0, 1.0, 2, False)
    add_face(1, 1.0, 3, False)
    add_face(0, -1.0, 4, False)
    add_face(2, 1.0, 5, True)

    return (
        np.ascontiguousarray(verts, dtype=np.float64),
        np.ascontiguousarray(faces, dtype=np.int32),
        np.ascontiguousarray(pids, dtype=np.int32),
    )


@pytest.mark.skipif(sharpcellwrap.wrap_surface is None, reason="nanobind _core 扩展未构建")
def test_nanobind_zero_copy_wrap_and_leak_control() -> None:
    verts, faces, pids = _make_dirty_open_cube(4)

    res = sharpcellwrap.wrap_surface(
        verts,
        faces,
        patch_ids=pids,
        enable_deterministic=True,
        enable_leak_check=True,
        exterior_seeds=[[0.0, 0.0, 0.9]],
        interior_seeds=[[0.0, 0.0, 0.0]],
    )
    assert res["is_geometry_valid"] is True
    assert res["status_code"] == "leak_detected"
    assert res["leak_path"]["is_detected"] is True
    assert res["leak_path"]["bottleneck_width"] > 0.05
    assert isinstance(res["vertices"], np.ndarray) and res["vertices"].dtype == np.float64
    assert isinstance(res["faces"], np.ndarray) and res["faces"].dtype == np.int32
    assert isinstance(res["patch_ids"], np.ndarray) and res["patch_ids"].dtype == np.int32
    assert res["vertices"].flags["C_CONTIGUOUS"]
    assert res["faces"].flags["C_CONTIGUOUS"]
    assert abs(res["signed_volume"] - 1.0) < 0.05
    assert res["cap_count"] >= 1
    assert res["mincut_nodes_contracted_count"] > 0

    # 启用足够大的 gap_closure_size 封堵顶面开口后，应无泄漏且返回 ok
    res_sealed = sharpcellwrap.wrap_surface(
        verts,
        faces,
        patch_ids=pids,
        gap_closure_size=res["leak_path"]["bottleneck_width"] * 2.5,
        enable_deterministic=True,
        enable_leak_check=True,
        exterior_seeds=[[0.0, 0.0, 0.9]],
        interior_seeds=[[0.0, 0.0, 0.0]],
    )
    assert res_sealed["is_geometry_valid"] is True
    assert res_sealed["status_code"] == "ok"
    assert res_sealed["leak_path"]["is_detected"] is False
    assert res_sealed["gap_closure_face_count"] > 0


def test_retention_gate_blocks_hallucination_baffle_and_mass_violation() -> None:
    case = {
        "track": "A_semantic_disambiguation",
        "flow_type": "internal_incompressible",
        "engineering_spec": "Internal duct: fluid enters at -X and exits at +X.",
        "openings": [
            {"opening_id": "cap_0", "mean_normal": [-1.0, 0.0, 0.0]},
            {"opening_id": "cap_1", "mean_normal": [1.0, 0.0, 0.0]},
        ],
    }

    needs_vlm, reason = should_route_to_vlm(case)
    assert needs_vlm is False
    assert "0llm" in reason

    fast = solve_0llm_fastpath(case)
    ok_fast, errs_fast = retention_gate_track_a(case, fast)
    assert ok_fast is True and not errs_fast

    bad_prop = {
        "cap_assignments": {
            "cap_0": {"role": "FUNCTIONAL_INLET", "bc_name": "inlet"},
            "cap_1": {"role": "ACCIDENTAL_HOLE_SEAL_WALL", "bc_name": "baffle_leak"},
            "cap_99": {"role": "FUNCTIONAL_OUTLET", "bc_name": "ghost"},
        },
        "extra_patch_bcs": {"-1": "wall_baffle"},
    }
    ok_bad, errs_bad = retention_gate_track_a(case, bad_prop)
    assert ok_bad is False
    assert any("HALLUCINATED_ID" in e for e in errs_bad)
    assert any("FORBIDDEN_BAFFLE" in e for e in errs_bad)
    assert any("MASS_CONSERVATION_VIOLATION" in e for e in errs_bad)

    fixed = repair_track_a(case, bad_prop)
    ok_fixed, errs_fixed = retention_gate_track_a(case, fixed)
    assert ok_fixed is True and not errs_fixed


def test_adaptive_cutaway_trigger_and_profile_axis() -> None:
    from sharpcellwrap.som_renderer import select_profile_axis, should_trigger_adaptive_cutaway

    planar_ops = [
        {"opening_id": "cap_0", "planarity": 1.0, "mean_normal": [-1.0, 0.0, 0.0]},
        {"opening_id": "cap_1", "planarity": 0.99, "mean_normal": [1.0, 0.0, 0.0]},
    ]
    trig0, low0, np0 = should_trigger_adaptive_cutaway(planar_ops, {"cap_0": 0.9, "cap_1": 0.95})
    assert trig0 is False and not low0 and not np0

    curved_ops = [
        {"opening_id": "cap_0", "planarity": 1.0, "mean_normal": [-1.0, 0.0, 0.0]},
        {"opening_id": "cap_1", "planarity": 0.53, "mean_normal": [0.7, 0.0, -0.7]},
    ]
    trig1, low1, np1 = should_trigger_adaptive_cutaway(curved_ops, {"cap_0": 1.0, "cap_1": 0.99})
    assert trig1 is True and np1 == ["cap_1"] and not low1
    # 所有法向都在 XZ 平面内，自动选定正交侧面 Y 轴（索引 1）
    assert select_profile_axis(curved_ops) == 1

    occluded_trig, low2, _ = should_trigger_adaptive_cutaway(planar_ops, {"cap_0": 1.0, "cap_1": 0.12})
    assert occluded_trig is True and low2 == ["cap_1"]
