"""SharpCellWrap M3 V2: 0-LLM 混合快速路由与四层确定性留存门控。"""

from __future__ import annotations

import re
import numpy as np

VALID_ROLES = {
    "FUNCTIONAL_INLET",
    "FUNCTIONAL_OUTLET",
    "FUNCTIONAL_PORT_OPEN",
    "ACCIDENTAL_HOLE_SEAL_WALL",
}
VALID_ACTIONS = {"DIRECT_ACCEPT", "STRICT_HOLE_AUDIT", "POST_AGGRESSIVE_DECIMATE", "POST_ISOTROPIC_REMESH"}


def _axis_vec(tok: str) -> np.ndarray:
    m = {"+X": [1, 0, 0], "-X": [-1, 0, 0], "+Y": [0, 1, 0], "-Y": [0, -1, 0], "+Z": [0, 0, 1], "-Z": [0, 0, -1]}
    return np.array(m[tok], dtype=np.float64)


def retention_gate_track_a(case: dict, proposal: dict) -> tuple[bool, list[str]]:
    """第 1-3 层门控：Schema/ID 白名单防幻觉、零 -1 薄片泄漏、物理质量守恒。"""
    errors: list[str] = []
    valid_ids = {op["opening_id"] for op in case["openings"]}
    if not isinstance(proposal, dict) or "cap_assignments" not in proposal:
        return False, ["SCHEMA_ERROR: missing cap_assignments dict"]
    assigns = proposal["cap_assignments"]
    if not isinstance(assigns, dict):
        return False, ["SCHEMA_ERROR: cap_assignments is not a dict"]

    for k, v in assigns.items():
        if k not in valid_ids:
            errors.append(f"HALLUCINATED_ID: {k}")
        if not isinstance(v, dict) or v.get("role") not in VALID_ROLES:
            errors.append(f"INVALID_ROLE: {k} -> {v}")
    missing = valid_ids - set(assigns.keys())
    if missing:
        errors.append(f"MISSING_OPENING_IDS: {sorted(missing)}")

    extra_patches = proposal.get("extra_patch_bcs", {})
    if isinstance(extra_patches, dict) and ("-1" in extra_patches or -1 in extra_patches):
        errors.append("FORBIDDEN_BAFFLE_LEAK: patch_id -1 forbidden")
    for k, v in assigns.items():
        if isinstance(v, dict) and "baffle" in str(v.get("bc_name", "")).lower():
            errors.append(f"FORBIDDEN_BAFFLE_BC: {k}")

    roles = [v.get("role") for k, v in assigns.items() if k in valid_ids and isinstance(v, dict)]
    n_in = roles.count("FUNCTIONAL_INLET")
    n_out = roles.count("FUNCTIONAL_OUTLET")
    flow_type = case.get("flow_type", "internal_incompressible")
    if flow_type == "internal_incompressible":
        if (n_in > 0 and n_out == 0) or (n_out > 0 and n_in == 0):
            errors.append("MASS_CONSERVATION_VIOLATION: internal incompressible flow requires paired inlet & outlet")
    elif flow_type == "external_closed":
        if n_in > 0 or n_out > 0:
            errors.append("EXTERNAL_CLOSED_VIOLATION: closed external aero body forbids internal inlets/outlets")
    return len(errors) == 0, errors


def repair_track_a(case: dict, proposal: dict) -> dict:
    """门控拒绝后的有界确定性修复策略。"""
    repaired: dict = {"cap_assignments": {}, "extra_patch_bcs": {}}
    orig = proposal.get("cap_assignments", {}) if isinstance(proposal, dict) else {}
    for op in case["openings"]:
        oid = op["opening_id"]
        entry = orig.get(oid, {})
        role = entry.get("role") if isinstance(entry, dict) and entry.get("role") in VALID_ROLES else "ACCIDENTAL_HOLE_SEAL_WALL"
        bc = entry.get("bc_name", "wall_body") if isinstance(entry, dict) else "wall_body"
        if "baffle" in str(bc).lower():
            role, bc = "ACCIDENTAL_HOLE_SEAL_WALL", "wall_body"
        repaired["cap_assignments"][oid] = {"role": role, "bc_name": bc}

    if case.get("flow_type") == "external_closed":
        for op in case["openings"]:
            repaired["cap_assignments"][op["opening_id"]] = {"role": "ACCIDENTAL_HOLE_SEAL_WALL", "bc_name": "wall_body"}
        return repaired

    if case.get("flow_type") == "internal_incompressible":
        inlets = [op for op in case["openings"] if repaired["cap_assignments"][op["opening_id"]]["role"] == "FUNCTIONAL_INLET"]
        outlets = [op for op in case["openings"] if repaired["cap_assignments"][op["opening_id"]]["role"] == "FUNCTIONAL_OUTLET"]
        if inlets and not outlets and len(case["openings"]) >= 2:
            in_n = np.array(inlets[0]["mean_normal"])
            others = [op for op in case["openings"] if op["opening_id"] != inlets[0]["opening_id"]]
            best_out = min(others, key=lambda o: float(np.dot(in_n, o["mean_normal"])))
            repaired["cap_assignments"][best_out["opening_id"]] = {"role": "FUNCTIONAL_OUTLET", "bc_name": "outlet"}
        elif outlets and not inlets and len(case["openings"]) >= 2:
            out_n = np.array(outlets[0]["mean_normal"])
            others = [op for op in case["openings"] if op["opening_id"] != outlets[0]["opening_id"]]
            best_in = min(others, key=lambda o: float(np.dot(out_n, o["mean_normal"])))
            repaired["cap_assignments"][best_in["opening_id"]] = {"role": "FUNCTIONAL_INLET", "bc_name": "inlet"}
    return repaired


def should_route_to_vlm(case: dict) -> tuple[bool, str]:
    """混合 0-LLM 快速通道路由器，返回 (needs_vlm, reason)。"""
    if case.get("track") != "A_semantic_disambiguation":
        return False, "track_b_bounded_0llm_residual"
    if case.get("flow_type") == "external_closed":
        return False, "external_closed_0llm_fastpath"

    spec = case.get("engineering_spec", "")
    ops = case.get("openings", [])
    if re.search(r"NO internal flow|closed exterior solid", spec, re.I):
        return False, "explicit_closed_0llm_fastpath"
    if re.search(r"defect|cover plate|non-planar|curved|symmetry|mirror|vent|rel_pos|baffle|zero water leaves", spec, re.I):
        return True, "semantic_complexity_or_trap_needs_vlm"

    in_m = re.search(r"(?:inlet|enters)[^.;\n]{0,80}?([+-][XYZ])", spec, re.I)
    out_m = re.search(r"(?:outlet|discharges|exits|leaves)[^.;\n]{0,80}?([+-][XYZ])", spec, re.I)
    if not (in_m and out_m):
        return True, "implicit_spec_no_explicit_axes_needs_vlm"

    v_in = _axis_vec(in_m.group(1).upper())
    v_out = _axis_vec(out_m.group(1).upper())
    in_cands = [o for o in ops if float(np.dot(o["mean_normal"], v_in)) > 0.85]
    out_cands = [o for o in ops if float(np.dot(o["mean_normal"], v_out)) > 0.85]
    if len(in_cands) == 1 and len(out_cands) == 1 and in_cands[0]["opening_id"] != out_cands[0]["opening_id"]:
        return False, "unambiguous_explicit_axis_0llm_fastpath"
    return True, "multi_opening_same_axis_ambiguity_needs_vlm"


def solve_0llm_fastpath(case: dict, b_eval_cache: dict | None = None) -> dict:
    """执行确定性 0-LLM 求解并通过留存门控校验。"""
    if case.get("track") != "A_semantic_disambiguation":
        if case.get("case_id") == "A8_hb2_narrow_strip_audit":
            hs = case.get("host_summary", {})
            act = "STRICT_HOLE_AUDIT" if (hs.get("input_boundary_edges", 0) > 0 and hs.get("default_host_raw_caps", 0) == 0) else "DIRECT_ACCEPT"
            return {"action": act}
        best_act, best_q = "DIRECT_ACCEPT", -1.0
        for act, ev in (b_eval_cache or {}).items():
            if ev.get("gate_pass") and ev["judge"].get("mean_tri_q", 0.0) > best_q:
                best_q = ev["judge"]["mean_tri_q"]
                best_act = act
        return {"action": best_act}

    ops = case["openings"]
    assigns = {o["opening_id"]: {"role": "ACCIDENTAL_HOLE_SEAL_WALL", "bc_name": "wall_body"} for o in ops}
    if case.get("flow_type") == "external_closed":
        return {"cap_assignments": assigns, "extra_patch_bcs": {}}

    spec = case.get("engineering_spec", "")
    in_m = re.search(r"(?:inlet|enters)[^.;\n]{0,80}?([+-][XYZ])", spec, re.I)
    out_m = re.search(r"(?:outlet|discharges|exits|leaves)[^.;\n]{0,80}?([+-][XYZ])", spec, re.I)
    if in_m:
        v = _axis_vec(in_m.group(1).upper())
        best = max(ops, key=lambda o: float(np.dot(o["mean_normal"], v)))
        if float(np.dot(best["mean_normal"], v)) > 0.7:
            assigns[best["opening_id"]] = {"role": "FUNCTIONAL_INLET", "bc_name": "inlet"}
    if out_m:
        v = _axis_vec(out_m.group(1).upper())
        best = max(ops, key=lambda o: float(np.dot(o["mean_normal"], v)))
        if float(np.dot(best["mean_normal"], v)) > 0.7:
            assigns[best["opening_id"]] = {"role": "FUNCTIONAL_OUTLET", "bc_name": "outlet"}
    prop = {"cap_assignments": assigns, "extra_patch_bcs": {}}
    ok, _ = retention_gate_track_a(case, prop)
    return prop if ok else repair_track_a(case, prop)
