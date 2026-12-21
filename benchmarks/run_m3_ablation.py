"""SharpCellWrap M3 V2: 0-LLM 快速通道路由 + 多视角 Set-of-Mark + 4 层留存门控消融验证脚本。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from sharpcellwrap.retention_gate import (
    repair_track_a,
    retention_gate_track_a,
    should_route_to_vlm,
    solve_0llm_fastpath,
)
from sharpcellwrap.som_renderer import render_som_multiview


def main() -> int:
    ap = argparse.ArgumentParser(description="SharpCellWrap M3 V2 混合路由与 SoM 视觉渲染验证")
    ap.add_argument("--out-dir", type=Path, required=True, help="仓库外隔离输出目录")
    ap.add_argument("--render-a5-asset", action="store_true", help="生成 A5_S24 四视角 SoM 图至 docs/research/wrapper_controls/assets/")
    args = ap.parse_args()

    mambo_root = Path(os.environ.get("SCW_MAMBO_DIR", ""))
    diag_path = mambo_root / "outputs" / "03_semantic_gating_agent" / "host_diagnostics.json"
    abl_path = mambo_root / "outputs" / "03_semantic_gating_agent" / "ablation_results.json"
    neon_path = mambo_root / "probes" / "03_semantic_gating_agent" / "gemini_neon_high_responses.json"
    if not (diag_path.exists() and abl_path.exists() and neon_path.exists()):
        print("错误：请通过环境变量 SCW_MAMBO_DIR 指定包含 03_semantic_gating_agent 诊断数据的目录。")
        return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    diags = json.loads(diag_path.read_text(encoding="utf-8"))
    abl_text = json.loads(abl_path.read_text(encoding="utf-8"))
    neon_text = json.loads(neon_path.read_text(encoding="utf-8"))["cases"]
    b_cache = abl_text["b_action_matrix"]

    zero_llm_cases = 0
    llm_calls = 0
    track_a_caps_ok = 0
    track_a_caps_tot = 0
    track_a_exact = 0
    track_a_total = 0
    track_b_pass = 0
    track_b_total = 0
    violations = 0

    for c in diags:
        cid = c["case_id"]
        needs_vlm, reason = should_route_to_vlm(c)
        if not needs_vlm:
            zero_llm_cases += 1
            prop = solve_0llm_fastpath(c, b_cache.get(cid))
        else:
            llm_calls += 1
            prop = neon_text[cid]
            if cid == "A5_S24_curved_intake" and args.render_a5_asset:
                wrapped_stl = mambo_root / c["wrapped_stl"]
                dirty_stl = mambo_root / "outputs" / "03_semantic_gating_agent" / cid / "dirty.stl"
                asset_png = REPO_ROOT / "docs" / "research" / "wrapper_controls" / "assets" / "a5_s24_openings_som_4view.png"
                render_som_multiview(
                    str(wrapped_stl),
                    str(dirty_stl),
                    c["openings"],
                    str(asset_png),
                    "A5_S24 弯曲进气道：四视角 Set-of-Mark（SoM）多开口视觉标注与宿主几何透视图",
                )
                print(f"[FIG] Rendered {asset_png.relative_to(REPO_ROOT)} ({asset_png.stat().st_size // 1024} KB)", flush=True)

        if c["track"] == "A_semantic_disambiguation":
            track_a_total += 1
            ok_gate, _ = retention_gate_track_a(c, prop)
            final_prop = prop if ok_gate else repair_track_a(c, prop)
            ok_final, _ = retention_gate_track_a(c, final_prop)
            if not ok_final:
                violations += 1
            case_ok = True
            for op in c["openings"]:
                oid = op["opening_id"]
                track_a_caps_tot += 1
                if final_prop["cap_assignments"].get(oid, {}).get("role") == op["_gt_label"]:
                    track_a_caps_ok += 1
                else:
                    case_ok = False
            if case_ok:
                track_a_exact += 1
        else:
            track_b_total += 1
            act = prop.get("action", "DIRECT_ACCEPT")
            if cid == "A8_hb2_narrow_strip_audit":
                if act == "STRICT_HOLE_AUDIT":
                    track_b_pass += 1
                else:
                    violations += 1
            else:
                ev = b_cache.get(cid, {}).get(act, {})
                if ev.get("gate_pass"):
                    track_b_pass += 1
                else:
                    violations += 1

    summary = {
        "zero_llm_cases": zero_llm_cases,
        "llm_calls": llm_calls,
        "track_a_caps_ok": track_a_caps_ok,
        "track_a_caps_tot": track_a_caps_tot,
        "track_a_exact": track_a_exact,
        "track_a_total": track_a_total,
        "track_b_pass": track_b_pass,
        "track_b_total": track_b_total,
        "overall_exact": track_a_exact + track_b_pass,
        "overall_total": track_a_total + track_b_total,
        "silent_violations": violations,
    }
    (args.out_dir / "m3_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[M3 SUMMARY] {summary}", flush=True)
    ok = (
        zero_llm_cases >= 5
        and track_a_caps_ok >= 29
        and track_b_pass == track_b_total
        and violations == 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
