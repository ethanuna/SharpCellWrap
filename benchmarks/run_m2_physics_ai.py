"""SharpCellWrap M2 Physics-AI 导出与百万面级图割配对加速基准脚本。

遵循 docs/common/测试与实验规范.md：
- 运行前强制校验 benchmarks/corpus_index.json 中全部外部公开数据集的字节数与 SHA-256
- 全部中间脏网格与输出写入仓库外隔离目录（--out-dir），绝不写入 E: 数据盘或仓库内
- 支持 --samples 3 采样中位数/极值，以及 --ab-mincut 交替顺序比较 Persistency+HLPP 与 DinicCSR
"""

from __future__ import annotations

import argparse
import csv
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from sharpcellwrap.judge import judge_stl_subprocess
from sharpcellwrap.physics_ai_export import (
    evaluate_named_group_accuracy,
    inject_industrial_dirty_defects,
    load_aerozoo_tar,
    load_multisolid_ascii_stl,
    subdivide_midpoint_to_target,
    validate_openfoam_multisolid_stl,
    validate_vtp_physicsnemo,
    write_bc_manifest_json,
    write_binary_stl_and_sidecars,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_corpus_index() -> dict[str, Path]:
    idx_path = REPO_ROOT / "benchmarks" / "corpus_index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    resolved: dict[str, Path] = {}
    for entry in idx["datasets"]:
        env_var = entry["env_var"]
        base = os.environ.get(env_var, "")
        if not base:
            raise RuntimeError(f"缺少环境变量 {env_var}，无法定位公开数据集 {entry['id']}")
        p = Path(base) / entry["relative_path"]
        if not p.exists():
            raise RuntimeError(f"公开数据集文件不存在: {p}")
        if p.stat().st_size != entry["bytes"]:
            raise RuntimeError(f"数据集字节数不匹配 ({entry['id']}): 实测 {p.stat().st_size} != 预期 {entry['bytes']}")
        actual_sha = sha256_file(p)
        if actual_sha != entry["sha256"]:
            raise RuntimeError(f"数据集 SHA-256 校验失败 ({entry['id']}): {actual_sha} != {entry['sha256']}")
        resolved[entry["id"]] = p
    print(f"[CORPUS SHA-256] 全部 {len(resolved)} 份公开数据集文件完整性校验通过。", flush=True)
    return resolved


def peak_rss_mb(handle: int) -> float | None:
    if os.name != "nt":
        return None

    class PMC(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("pf", wintypes.DWORD),
            ("peak_ws", ctypes.c_size_t),
            ("ws", ctypes.c_size_t),
            ("qpp", ctypes.c_size_t),
            ("qp", ctypes.c_size_t),
            ("qpn", ctypes.c_size_t),
            ("qn", ctypes.c_size_t),
            ("pu", ctypes.c_size_t),
            ("ppu", ctypes.c_size_t),
        ]

    p = PMC()
    p.cb = ctypes.sizeof(p)
    if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(p), p.cb):
        return round(p.peak_ws / (1024 * 1024), 1)
    return None


def run_cmd_json(cmd: list[str], env: dict[str, str], timeout: int = 600) -> dict:
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    timed_out = False
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        rss = peak_rss_mb(int(proc._handle)) if os.name == "nt" else None
        proc.kill()
        out, err = proc.communicate()
    else:
        rss = peak_rss_mb(int(proc._handle)) if os.name == "nt" else None
    dt = round(time.perf_counter() - t0, 3)
    res: dict = {
        "wall_s": dt,
        "peak_rss_mb": rss,
        "exit_status": proc.returncode,
        "termination": "timeout" if timed_out else ("converged" if proc.returncode == 0 else "error"),
    }
    jlines = [ln for ln in (out or "").splitlines() if ln.strip().startswith("{")]
    if not timed_out and proc.returncode == 0 and jlines:
        res.update(json.loads(jlines[-1]))
    else:
        el = [ln.strip() for ln in (err or out or "").splitlines() if ln.strip()]
        res["status_code"] = "timeout" if timed_out else "cli_error"
        res["error_tail"] = el[-1][:240] if el else f"rc={proc.returncode}"
    return res


def run_case(
    exe: Path,
    out_root: Path,
    case_id: str,
    dataset: str,
    license_str: str,
    unit_system: str,
    ref_verts: np.ndarray,
    ref_faces: np.ndarray,
    ref_pids: np.ndarray,
    patch_names: dict[int, str],
    dirty_verts: np.ndarray,
    dirty_faces: np.ndarray,
    dirty_pids: np.ndarray,
    env_cpp: dict[str, str],
    env_py: dict[str, str],
    samples: int = 1,
    ab_mincut: bool = False,
    timeout: int = 600,
) -> dict:
    cdir = out_root / case_id
    cdir.mkdir(parents=True, exist_ok=True)
    in_stl = cdir / "dirty_input.stl"
    in_fids = cdir / "dirty_input.fids"
    in_names = cdir / "patch_names.scwmap"
    clean_ref_stl = cdir / "clean_ref.stl"

    out_stl = cdir / "wrapped.stl"
    out_fids = cdir / "wrapped.fids"
    out_caps = cdir / "wrapped_caps.json"
    out_vtp = cdir / "wrapped_physicsnemo.vtp"
    out_of = cdir / "wrapped_openfoam.stl"
    out_manifest = cdir / "bc_manifest.json"

    write_binary_stl_and_sidecars(dirty_verts, dirty_faces, dirty_pids, patch_names, str(in_stl), str(in_fids), str(in_names))
    write_binary_stl_and_sidecars(ref_verts, ref_faces, ref_pids, patch_names, str(clean_ref_stl), None, None)

    print(f"\n[M2] Running {case_id} ({len(dirty_faces):,} dirty tris, {len(patch_names)} named BCs, samples={samples})...", flush=True)

    # 计时采样（关闭多余 VTP/OpenFOAM 写盘以测纯内核 + 最终一次含完整导出）
    pdinic_walls, pdinic_mc, pdinic_rss = [], [], []
    hlpp_walls, hlpp_mc, hlpp_rss = [], [], []
    dinic_walls, dinic_mc, dinic_rss = [], [], []
    ab_summary = None

    if ab_mincut:
        solvers = [
            ("persistency_dinic", pdinic_walls, pdinic_mc, pdinic_rss),
            ("dinic", dinic_walls, dinic_mc, dinic_rss),
            ("hlpp", hlpp_walls, hlpp_mc, hlpp_rss),
        ]
        for i in range(max(1, samples)):
            # 循环交替顺序，抵消缓存预热与频率漂移偏差
            shift = i % len(solvers)
            seq = solvers[shift:] + solvers[:shift]
            for solver, w_list, mc_list, r_list in seq:
                tmp_stl = cdir / f"timing_{solver}.stl"
                r = run_cmd_json(
                    [str(exe), str(in_stl), str(tmp_stl), "--in-faceids", str(in_fids), "--mincut-solver", solver],
                    env_cpp,
                    timeout=timeout,
                )
                w_list.append(r["wall_s"])
                mc_list.append(r.get("t_stage3_mc_s", -1.0))
                if r.get("peak_rss_mb") is not None:
                    r_list.append(r["peak_rss_mb"])
                print(
                    f"    [A/B/C sample {i + 1}/{samples} {solver:17s}] wall={r['wall_s']:6.2f}s "
                    f"s3_mc={r.get('t_stage3_mc_s', -1):6.2f}s contracted={r.get('mincut_contracted', 0)}/{r.get('mincut_contracted', 0) + r.get('mincut_solved', 0)} "
                    f"rss={r.get('peak_rss_mb')}MB term={r['termination']}",
                    flush=True,
                )
        ab_summary = {
            "samples": samples,
            "pdinic_wall_median_s": round(statistics.median(pdinic_walls), 3),
            "pdinic_wall_min_s": round(min(pdinic_walls), 3),
            "pdinic_wall_max_s": round(max(pdinic_walls), 3),
            "pdinic_mc_median_s": round(statistics.median(pdinic_mc), 3),
            "pdinic_rss_median_mb": round(statistics.median(pdinic_rss), 1) if pdinic_rss else None,
            "hlpp_wall_median_s": round(statistics.median(hlpp_walls), 3),
            "hlpp_wall_min_s": round(min(hlpp_walls), 3),
            "hlpp_wall_max_s": round(max(hlpp_walls), 3),
            "hlpp_mc_median_s": round(statistics.median(hlpp_mc), 3),
            "hlpp_rss_median_mb": round(statistics.median(hlpp_rss), 1) if hlpp_rss else None,
            "dinic_wall_median_s": round(statistics.median(dinic_walls), 3),
            "dinic_wall_min_s": round(min(dinic_walls), 3),
            "dinic_wall_max_s": round(max(dinic_walls), 3),
            "dinic_mc_median_s": round(statistics.median(dinic_mc), 3),
            "dinic_rss_median_mb": round(statistics.median(dinic_rss), 1) if dinic_rss else None,
        }
    elif samples > 1:
        for i in range(samples):
            tmp_stl = cdir / "timing_pdinic.stl"
            r = run_cmd_json(
                [str(exe), str(in_stl), str(tmp_stl), "--in-faceids", str(in_fids), "--mincut-solver", "persistency_dinic"],
                env_cpp,
                timeout=timeout,
            )
            pdinic_walls.append(r["wall_s"])
            pdinic_mc.append(r.get("t_stage3_mc_s", -1.0))
            if r.get("peak_rss_mb") is not None:
                pdinic_rss.append(r["peak_rss_mb"])

    # 完整交付跑次（带 VTP、OpenFOAM 多 solid STL、caps.json 与 .fids）
    cmd = [
        str(exe), str(in_stl), str(out_stl),
        "--in-faceids", str(in_fids),
        "--patch-names", str(in_names),
        "--out-faceids", str(out_fids),
        "--out-caps", str(out_caps),
        "--out-vtp", str(out_vtp),
        "--out-openfoam-stl", str(out_of),
        "--mincut-solver", "persistency_dinic",
    ]
    wr = run_cmd_json(cmd, env_cpp, timeout=timeout)
    if pdinic_walls:
        wr["core_wall_median_s"] = round(statistics.median(pdinic_walls), 3)
        wr["core_wall_min_s"] = round(min(pdinic_walls), 3)
        wr["core_wall_max_s"] = round(max(pdinic_walls), 3)
        wr["core_mc_median_s"] = round(statistics.median(pdinic_mc), 3)
    else:
        wr["core_wall_median_s"] = wr["wall_s"]
        wr["core_mc_median_s"] = wr.get("t_stage3_mc_s", 0.0)

    if wr.get("termination") != "converged" or not out_stl.exists():
        print(f"  FAIL wrap: {wr}", flush=True)
        return {"case_id": case_id, "pass": False, "wrap": wr, "ab": ab_summary}

    jr = judge_stl_subprocess(sys.executable, str(out_stl), str(clean_ref_stl), env=env_py, timeout=timeout)
    ge = evaluate_named_group_accuracy(str(out_stl), str(out_fids), ref_verts, ref_faces, ref_pids, patch_names)
    vtp_chk = validate_vtp_physicsnemo(str(out_vtp), jr["out_faces"])
    of_chk = validate_openfoam_multisolid_stl(str(out_of), jr["out_faces"], list(patch_names.values()))

    artifacts = {
        "watertight_stl": out_stl.name,
        "physicsnemo_vtp": out_vtp.name,
        "openfoam_stl": out_of.name,
        "faceids": out_fids.name,
        "caps_json": out_caps.name,
    }
    manifest = write_bc_manifest_json(
        str(out_manifest), case_id, dataset, license_str, unit_system, wr, jr, ge, vtp_chk, of_chk, patch_names, artifacts
    )

    ok_all = (
        bool(jr.get("strict_pass"))
        and ge["area_acc_pct"] >= 99.0
        and ge["baffle_leak_tris"] == 0
        and vtp_chk["vtp_valid"]
        and of_chk["openfoam_valid"]
    )
    print(
        f"  {'PASS' if ok_all else 'FAIL'} | wall={wr['wall_s']:6.2f}s (core_med={wr['core_wall_median_s']:6.2f}s, "
        f"s1={wr.get('t_stage1_s',0):.1f}s s2={wr.get('t_stage2_s',0):.1f}s s3wv={wr.get('t_stage3_wv_s',0):.1f}s "
        f"s3wt={wr.get('t_stage3_wt_s',0):.1f}s s3mc={wr.get('t_stage3_mc_s',0):.2f}s pol={wr.get('t_polish_s',0):.1f}s) | "
        f"rss={wr['peak_rss_mb']}MB | contracted={wr.get('mincut_contracted',0)}/{wr.get('mincut_contracted',0)+wr.get('mincut_solved',0)} | "
        f"out={jr['out_faces']:,} | si={jr['self_intersect_faces']} | sliver<1={wr.get('sliver_below_1deg_before')}->{wr.get('sliver_below_1deg_after')} | "
        f"bc_area={ge['area_acc_pct']}% | vtp={vtp_chk['vtp_valid']} | of={of_chk['openfoam_valid']}",
        flush=True,
    )
    return {
        "case_id": case_id,
        "dataset": dataset,
        "license": license_str,
        "unit_system": unit_system,
        "in_dirty_tris": int(len(dirty_faces)),
        "num_named_groups": int(len(patch_names)),
        "wrap": wr,
        "judge": jr,
        "group_eval": ge,
        "vtp_check": vtp_chk,
        "openfoam_check": of_chk,
        "simready_ready": manifest["simready_physicsnemo_ready"],
        "ab": ab_summary,
        "pass": ok_all,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="SharpCellWrap M2 工业基准与百万面最小割配对加速验证")
    ap.add_argument("--exe", type=Path, required=True, help="sharpcellwrap 可执行文件路径")
    ap.add_argument("--step-exe", type=Path, default=None, help="可选隔离 OCCT scw_step_tess 可执行路径")
    ap.add_argument("--out-dir", type=Path, required=True, help="仓库外隔离输出目录")
    ap.add_argument("--samples", type=int, default=3, help="百万面及核心用例采样次数（>=3）")
    ap.add_argument("--ab-mincut", action="store_true", help="对 668k 与 1.05M 用例执行 HLPP vs Dinic 交替配对 A/B 比较")
    ap.add_argument("--write-baseline-csv", action="store_true", help="写入最新研究课题基线 CSV")
    args = ap.parse_args()

    corpus = verify_corpus_index()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    env_cpp = dict(os.environ)
    extra_bins = []
    vcpkg_root = env_cpp.get("VCPKG_ROOT", "")
    if os.name == "nt" and vcpkg_root:
        extra_bins.append(str(Path(vcpkg_root) / "installed" / "x64-windows" / "bin"))
    occt_root = Path(os.environ.get("OCCT_ROOT", r"D:\Opencascade\opencascade-7.9.3-vc14-64"))
    occt_3p = Path(os.environ.get("OCCT_3RDPARTY_DIR", r"D:\Opencascade\3rdparty-vc14-64"))
    if os.name == "nt" and (occt_root / "win64" / "vc14" / "bin").exists():
        extra_bins.append(str(occt_root / "win64" / "vc14" / "bin"))
    if os.name == "nt" and occt_3p.exists():
        for entry in occt_3p.iterdir():
            for sub in (entry / "bin", entry / "bin" / "win64"):
                if sub.exists():
                    extra_bins.append(str(sub))
    if extra_bins:
        env_cpp["PATH"] = ";".join(extra_bins) + ";" + env_cpp.get("PATH", "")

    env_py = dict(os.environ)
    results = []

    # 1. AeroZoo v1.3 Case 16 (CC BY 4.0, SI meters)
    v, f, p, names, _ = load_aerozoo_tar(str(corpus["aerozoo_case16"]))
    dv, df, dp = inject_industrial_dirty_defects(v, f, p, seed=1016, drop_frac=0.005, flip_frac=0.10, dup_frac=0.004, add_baffle=True)
    results.append(run_case(
        args.exe, args.out_dir, "AeroZoo_v13_case16", "nvidia/AeroZoo v1.3", "CC BY 4.0", "m",
        v, f, p, names, dv, df, dp, env_cpp, env_py, samples=1, timeout=300,
    ))

    # 2. AeroZoo v1.3 Case 10 (CC BY 4.0, SI meters)
    v, f, p, names, _ = load_aerozoo_tar(str(corpus["aerozoo_case10"]))
    dv, df, dp = inject_industrial_dirty_defects(v, f, p, seed=1010, drop_frac=0.005, flip_frac=0.10, dup_frac=0.004, add_baffle=True)
    results.append(run_case(
        args.exe, args.out_dir, "AeroZoo_v13_case10", "nvidia/AeroZoo v1.3", "CC BY 4.0", "m",
        v, f, p, names, dv, df, dp, env_cpp, env_py, samples=1, timeout=300,
    ))

    # 3. 可选隔离 OCCT STEP -> STL + .fids
    if args.step_exe and args.step_exe.exists():
        step_dir = args.out_dir / "HiLift_STEP_isolated"
        step_dir.mkdir(parents=True, exist_ok=True)
        step_stl = step_dir / "crmhl_occt.stl"
        step_fids = step_dir / "crmhl_occt.fids"
        tess = run_cmd_json([str(args.step_exe), str(corpus["hilift_lhc001_stp"]), str(step_stl), str(step_fids), "20.0"], env_cpp, timeout=240)
        print(f"\n[M2 OCCT SUBPROCESS] {tess}", flush=True)
        if tess.get("termination") == "converged" and step_stl.exists():
            import struct

            with open(step_stl, "rb") as fp:
                fp.read(80)
                n_tri = struct.unpack("<I", fp.read(4))[0]
                dt = np.dtype([("n", "<3f4"), ("v0", "<3f4"), ("v1", "<3f4"), ("v2", "<3f4"), ("attr", "<u2")])
                arr = np.frombuffer(fp.read(n_tri * 50), dtype=dt)
            pts = np.ascontiguousarray(np.concatenate([arr["v0"], arr["v1"], arr["v2"]], axis=0), dtype=np.float64)
            uniq, inv = np.unique(pts.view(np.dtype((np.void, pts.dtype.itemsize * 3))), return_inverse=True)
            sv = uniq.view(pts.dtype).reshape(-1, 3)
            sf = inv.reshape(3, n_tri).T.astype(np.int32)
            sp = np.loadtxt(str(step_fids), dtype=np.int32)
            assert len(sf) == len(sp), f"STEP STL/fids length mismatch: {len(sf)} != {len(sp)}"
            sp_grp = (sp % 8) + 1
            s_names = {i: f"crm_brep_zone_{i}" for i in range(1, 9)}
            sdv, sdf, sdp = inject_industrial_dirty_defects(sv, sf, sp_grp, seed=2001, drop_frac=0.004, flip_frac=0.10, dup_frac=0.003, add_baffle=True)
            results.append(run_case(
                args.exe, args.out_dir, "HiLift_CRMHL_STEP_occt", "nvidia/HiLiftAeroML (STEP via isolated OCCT)", "CC BY 4.0", "in",
                sv, sf, sp_grp, s_names, sdv, sdf, sdp, env_cpp, env_py, samples=1, timeout=360,
            ))

    # 4. HiLiftAeroML 668k 19-solid (CC BY 4.0, Imperial inches)
    hl_v, hl_f, hl_p, hl_names = load_multisolid_ascii_stl(str(corpus["hilift_lhc001_stl"]))
    dv, df, dp = inject_industrial_dirty_defects(hl_v, hl_f, hl_p, seed=2010, drop_frac=0.004, flip_frac=0.10, dup_frac=0.002, add_baffle=True)
    results.append(run_case(
        args.exe, args.out_dir, "HiLift_CRMHL_668k", "nvidia/HiLiftAeroML", "CC BY 4.0", "in",
        hl_v, hl_f, hl_p, hl_names, dv, df, dp, env_cpp, env_py, samples=args.samples, ab_mincut=args.ab_mincut, timeout=420,
    ))

    # 5. HiLiftAeroML 1.05M-face stress test (CC BY 4.0, Imperial inches)
    mv, mf, mp = subdivide_midpoint_to_target(hl_v, hl_f, hl_p, target_faces=1050000)
    mdv, mdf, mdp = inject_industrial_dirty_defects(mv, mf, mp, seed=3001, drop_frac=0.003, flip_frac=0.10, dup_frac=0.002, add_baffle=True)
    assert len(mdf) >= 1000000
    results.append(run_case(
        args.exe, args.out_dir, "HiLift_CRMHL_1M_stress", "nvidia/HiLiftAeroML (1.05M stress)", "CC BY 4.0", "in",
        mv, mf, mp, hl_names, mdv, mdf, mdp, env_cpp, env_py, samples=args.samples, ab_mincut=args.ab_mincut, timeout=600,
    ))

    # 6. DrivAerML 753k 49-solid (CC BY-SA 4.0, eval-only auxiliary, SI meters)
    da_v, da_f, da_p, da_names = load_multisolid_ascii_stl(str(corpus["drivaerml_run1_stl"]))
    dv, df, dp = inject_industrial_dirty_defects(da_v, da_f, da_p, seed=4001, drop_frac=0.004, flip_frac=0.10, dup_frac=0.002, add_baffle=True)
    results.append(run_case(
        args.exe, args.out_dir, "DrivAerML_753k_aux", "DrivAerML (eval-only aux)", "CC BY-SA 4.0", "m",
        da_v, da_f, da_p, da_names, dv, df, dp, env_cpp, env_py, samples=1, timeout=480,
    ))

    (args.out_dir / "m2_summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.write_baseline_csv:
        p_exit = REPO_ROOT / "docs" / "research" / "physics_ai_exit" / "基线数据.csv"
        with open(p_exit, "w", newline="", encoding="utf-8") as fp:
            w = csv.writer(fp)
            w.writerow([
                "case_id", "dataset", "license", "unit", "input_tris", "output_tris", "named_groups",
                "core_wall_median_s", "full_export_wall_s", "s3_mincut_s", "peak_rss_mb",
                "strict_pass", "self_intersect_faces", "bc_area_acc_pct", "baffle_leak",
                "vtp_valid", "openfoam_valid", "sliver_lt1_before", "sliver_lt1_after",
            ])
            for r in results:
                wr, jr, ge = r["wrap"], r["judge"], r["group_eval"]
                w.writerow([
                    r["case_id"], r["dataset"], r["license"], r["unit_system"],
                    r["in_dirty_tris"], jr.get("out_faces", 0), r["num_named_groups"],
                    wr.get("core_wall_median_s", 0), wr.get("wall_s", 0), wr.get("t_stage3_mc_s", 0),
                    wr.get("peak_rss_mb", ""), jr.get("strict_pass", False), jr.get("self_intersect_faces", -1),
                    ge.get("area_acc_pct", 0), ge.get("baffle_leak_tris", -1),
                    r["vtp_check"]["vtp_valid"], r["openfoam_check"]["openfoam_valid"],
                    wr.get("sliver_below_1deg_before", ""), wr.get("sliver_below_1deg_after", ""),
                ])

        p_mc = REPO_ROOT / "docs" / "research" / "mincut_scaling" / "基线数据.csv"
        with open(p_mc, "w", newline="", encoding="utf-8") as fp:
            w = csv.writer(fp)
            w.writerow([
                "case_id", "input_tris", "delaunay_tets", "nodes_contracted", "nodes_solved",
                "pdinic_wall_median_s", "pdinic_wall_min_s", "pdinic_wall_max_s", "pdinic_mc_median_s", "pdinic_rss_mb",
                "dinic_wall_median_s", "dinic_mc_median_s", "dinic_rss_mb",
                "hlpp_wall_median_s", "hlpp_mc_median_s", "hlpp_rss_mb",
                "speedup_vs_dinic_mc_x", "speedup_vs_hlpp_mc_x",
            ])
            for r in results:
                if r.get("ab") is None:
                    continue
                ab = r["ab"]
                wr = r["wrap"]
                sp_dinic = round(ab["dinic_mc_median_s"] / max(ab["pdinic_mc_median_s"], 1e-3), 2)
                sp_hlpp = round(ab["hlpp_mc_median_s"] / max(ab["pdinic_mc_median_s"], 1e-3), 2)
                w.writerow([
                    r["case_id"], r["in_dirty_tris"], wr.get("delaunay_tets", 0),
                    wr.get("mincut_contracted", 0), wr.get("mincut_solved", 0),
                    ab["pdinic_wall_median_s"], ab["pdinic_wall_min_s"], ab["pdinic_wall_max_s"],
                    ab["pdinic_mc_median_s"], ab["pdinic_rss_median_mb"],
                    ab["dinic_wall_median_s"], ab["dinic_mc_median_s"], ab["dinic_rss_median_mb"],
                    ab["hlpp_wall_median_s"], ab["hlpp_mc_median_s"], ab["hlpp_rss_median_mb"],
                    sp_dinic, sp_hlpp,
                ])

    all_ok = all(r.get("pass") for r in results)
    m1m = next((r for r in results if r["case_id"] == "HiLift_CRMHL_1M_stress"), None)
    perf_ok = bool(m1m and m1m["wrap"]["core_wall_median_s"] < 60.0 and (m1m["wrap"]["peak_rss_mb"] or 0) < 2500.0)
    print(f"\n[M2 SUMMARY] all_cases_pass={all_ok} | 1M_perf_gate(<60s,<2.5GB)={perf_ok}")
    return 0 if (all_ok and perf_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
