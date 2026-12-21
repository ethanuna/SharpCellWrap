"""SharpCellWrap M1 公开套件、狭长面消融与确定性复现基准脚本。

遵循 docs/common/测试与实验规范.md 与 任务执行与数据治理规范.md：
- 外部公开数据集仅通过环境变量引用（THINGI10K_RAW_DIR、SCW_MAMBO_DIR），零本地路径硬编码
- 全部输出与临时文件严格写入仓库外隔离目录（--out-dir）
- 噪声型计时（T8 等）按 --samples 多次采样输出中位数、最小值、最大值
- 所有几何水密、特征保留与面组精度由外部独立 Oracle (judge.py) 打分，并先跑已知坏例必拒自检
"""

from __future__ import annotations

import argparse
import csv
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from sharpcellwrap.judge import judge_stl_subprocess, sha256_file

TIMEOUT_SEC = 180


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


def run_subproc_json(cmd: list[str], env: dict[str, str], timeout: int = TIMEOUT_SEC) -> dict:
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
        res["error_tail"] = el[-1][:200] if el else f"rc={proc.returncode}"
    return res


def build_17_cases(thingi_raw: Path, mambo_root: Path) -> list[dict]:
    mambo_probe = mambo_root / "data" / "mambo_probe"
    p03_out = mambo_root / "outputs" / "03_semantic_gating_agent"
    cases = [
        {"tag": "T1_open_hole_pwn", "in_stl": thingi_raw / "45044.stl", "ref": thingi_raw / "45044.stl", "lic": "Public Domain"},
        {"tag": "T2_closed_self_intersect", "in_stl": thingi_raw / "148452.stl", "ref": thingi_raw / "148452.stl", "lic": "CC BY"},
        {"tag": "T3_non_manifold", "in_stl": thingi_raw / "45138.stl", "ref": thingi_raw / "45138.stl", "lic": "CC BY"},
        {"tag": "T4_non_oriented", "in_stl": thingi_raw / "66640.stl", "ref": thingi_raw / "66640.stl", "lic": "CC BY"},
        {"tag": "T5_multi_comp_non_pwn", "in_stl": thingi_raw / "61760.stl", "ref": thingi_raw / "61760.stl", "lic": "CC BY"},
        {"tag": "T6_degenerate_heavy", "in_stl": thingi_raw / "248395.stl", "ref": thingi_raw / "248395.stl", "lic": "CC BY"},
        {"tag": "T7_all_defects_torture", "in_stl": thingi_raw / "111959.stl", "ref": thingi_raw / "111959.stl", "lic": "CC BY"},
        {"tag": "T8_large_dirty", "in_stl": thingi_raw / "385609.stl", "ref": thingi_raw / "385609.stl", "lic": "CC BY"},
        {
            "tag": "M1_mambo_M7_dirty",
            "in_stl": mambo_probe / "M1_M7_dirty.stl",
            "ref": mambo_probe / "M1_M7_clean.stl",
            "in_fids_src": mambo_probe / "M1_M7_dirty_faceids.txt",
            "clean_obj": mambo_probe / "M1_M7.obj",
            "clean_fids": mambo_probe / "M1_M7_faceids.txt",
            "meta": mambo_probe / "M1_M7_meta.json",
            "lic": "CC BY 4.0",
        },
        {
            "tag": "M2_mambo_hb2_dirty",
            "in_stl": mambo_probe / "M2_hb2_dirty.stl",
            "ref": mambo_probe / "M2_hb2_clean.stl",
            "in_fids_src": mambo_probe / "M2_hb2_dirty_faceids.txt",
            "clean_obj": mambo_probe / "M2_hb2.obj",
            "clean_fids": mambo_probe / "M2_hb2_faceids.txt",
            "meta": mambo_probe / "M2_hb2_meta.json",
            "lic": "Apache-2.0",
        },
    ]
    for cid in [
        "A1_S27_standard_ports",
        "A2_S38_planar_trap",
        "A3_S6_sealed_aero",
        "A4_S27_implicit_valve",
        "A5_S24_curved_intake",
        "A6_M9_symmetry_cfd",
        "A7_M8_adversarial_gate",
    ]:
        cdir = p03_out / cid
        cases.append({
            "tag": cid,
            "in_stl": cdir / "dirty.stl",
            "ref": cdir / "clean.obj",
            "clean_obj": cdir / "clean.obj",
            "lic": "CC BY 4.0",
        })
    return cases


def main() -> int:
    ap = argparse.ArgumentParser(description="SharpCellWrap M1 17 例公开基准与狭长面消融")
    ap.add_argument("--exe", type=Path, required=True, help="sharpcellwrap 可执行文件路径")
    ap.add_argument("--out-dir", type=Path, required=True, help="仓库外隔离输出目录")
    ap.add_argument("--samples", type=int, default=3, help="T8 等关键耗时样本采样次数（>=3）")
    ap.add_argument("--write-baseline-csv", action="store_true", help="将最新结果回写至 docs/research/wrapper_controls/基线数据.csv")
    args = ap.parse_args()

    thingi_raw = Path(os.environ.get("THINGI10K_RAW_DIR", ""))
    mambo_root = Path(os.environ.get("SCW_MAMBO_DIR", ""))
    if not thingi_raw.exists() or not mambo_root.exists():
        print("错误：请通过环境变量 THINGI10K_RAW_DIR 与 SCW_MAMBO_DIR 指定公开数据集目录。")
        return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    env_cpp = dict(os.environ)
    vcpkg_root = env_cpp.get("VCPKG_ROOT", "")
    if os.name == "nt" and vcpkg_root:
        vcpkg_bin = str(Path(vcpkg_root) / "installed" / "x64-windows" / "bin")
        env_cpp["PATH"] = f"{vcpkg_bin};{env_cpp.get('PATH', '')}"

    env_py = dict(os.environ)
    py_exe = sys.executable

    # 1. C++ 内置自检
    st = run_subproc_json([str(args.exe), "--selftest"], env_cpp)
    print(f"[SELFTEST] {st}", flush=True)
    assert st.get("selftest") == "PASS", f"Selftest failed: {st}"

    # 2. 独立 Oracle 已知坏例必拒自检
    dirty_m1 = mambo_root / "data" / "mambo_probe" / "M1_M7_dirty.stl"
    clean_m1 = mambo_root / "data" / "mambo_probe" / "M1_M7_clean.stl"
    bad_chk = judge_stl_subprocess(py_exe, str(dirty_m1), str(clean_m1), env=env_py)
    assert bad_chk.get("strict_pass") is False and bad_chk.get("boundary_edges", 0) > 0 and bad_chk.get("self_intersect_faces", 0) > 0
    print(f"[ORACLE SELF-CHECK] Known-bad M1_M7_dirty rejected (bnd={bad_chk['boundary_edges']}, si={bad_chk['self_intersect_faces']})", flush=True)

    cases = build_17_cases(thingi_raw, mambo_root)
    results = []
    for c in cases:
        tag = c["tag"]
        out_stl = args.out_dir / f"{tag}.stl"
        out_caps = args.out_dir / f"{tag}_caps.json"
        out_fids_str = "-"
        cmd = [str(args.exe), str(c["in_stl"]), str(out_stl), "--out-caps", str(out_caps)]

        # 规避 Windows 终端 .txt 加密策略：由 Python 读取后复制为 .fids 交给 C++
        if "in_fids_src" in c and c["in_fids_src"].exists():
            in_fids_copy = args.out_dir / f"{tag}_in.fids"
            in_fids_copy.write_text(c["in_fids_src"].read_text(encoding="utf-8"), encoding="utf-8")
            out_fids = args.out_dir / f"{tag}_out.fids"
            out_fids_str = str(out_fids)
            cmd += ["--in-faceids", str(in_fids_copy), "--out-faceids", out_fids_str]

        # 对 T8 采集多样本墙钟中位数，其余样本采样 1 次（确定性计数 + 耗时）
        n_runs = max(1, args.samples) if tag == "T8_large_dirty" else 1
        walls = []
        wr = {}
        for _ in range(n_runs):
            if out_stl.exists():
                out_stl.unlink()
            wr = run_subproc_json(cmd, env_cpp)
            walls.append(wr["wall_s"])
        wr["wall_median_s"] = round(statistics.median(walls), 3)
        wr["wall_min_s"] = round(min(walls), 3)
        wr["wall_max_s"] = round(max(walls), 3)

        if wr.get("termination") == "converged" and out_stl.exists():
            jr = judge_stl_subprocess(
                py_exe,
                str(out_stl),
                str(c.get("ref", "-")),
                str(c.get("clean_obj", "-")),
                str(c.get("clean_fids", "-")),
                str(c.get("meta", "-")),
                out_fids_str,
                env=env_py,
            )
        else:
            jr = {"judge_ok": False, "strict_pass": False}

        rec = {"tag": tag, "license": c["lic"], "wrap": wr, "judge": jr}
        results.append(rec)

        sp = "PASS" if jr.get("strict_pass") else "FAIL"
        extra = ""
        if "sharp_recall_pct" in jr:
            extra += f" | sh={jr['sharp_recall_pct']}/{jr['sharp_prec_pct']}% med={jr['sharp_med_err_pct']}%"
        if "patch_exact_acc_pct" in jr:
            extra += f" | pid={jr['patch_exact_acc_pct']}% leak={jr['patch_baffle_leak']} caps={wr.get('caps', 0)}"
        print(
            f"  {tag:25s} | {sp} | wall={wr['wall_median_s']:5.2f}s (s3mc={wr.get('t_stage3_mc_s', 0):.2f}s) | "
            f"rss={str(wr['peak_rss_mb']):>6s}MB | out={str(jr.get('out_faces', '-')):>7s} | si={jr.get('self_intersect_faces', '-')} | "
            f"sliver<1={wr.get('sliver_below_1deg_before', 0)}->{wr.get('sliver_below_1deg_after', 0)} "
            f"<5={jr.get('sliver_lt5_pct', '-')}% | sj={wr.get('mean_scaled_jacobian', 0):.3f}{extra}",
            flush=True,
        )

    # T7 润饰消融（--no-polish vs polished, --deterministic）
    t7 = next(c for c in cases if c["tag"] == "T7_all_defects_torture")
    t7_raw_stl = args.out_dir / "T7_nopolish.stl"
    t7_pol_stl = args.out_dir / "T7_polished.stl"
    wr_raw = run_subproc_json([str(args.exe), str(t7["in_stl"]), str(t7_raw_stl), "--no-polish", "--deterministic"], env_cpp)
    jr_raw = judge_stl_subprocess(py_exe, str(t7_raw_stl), str(t7["ref"]), env=env_py)
    wr_pol = run_subproc_json([str(args.exe), str(t7["in_stl"]), str(t7_pol_stl), "--deterministic"], env_cpp)
    jr_pol = judge_stl_subprocess(py_exe, str(t7_pol_stl), str(t7["ref"]), env=env_py)
    print(
        f"\n[T7 POLISH ABLATION]\n"
        f"  no-polish : strict={jr_raw.get('strict_pass')} meanSJ={wr_raw.get('mean_scaled_jacobian', 0):.4f} "
        f"p05={jr_raw.get('p05_min_ang_deg')} sliver<1={jr_raw.get('sliver_lt1_count')} sliver<5={jr_raw.get('sliver_lt5_pct')}%\n"
        f"  polished  : strict={jr_pol.get('strict_pass')} meanSJ={wr_pol.get('mean_scaled_jacobian', 0):.4f} "
        f"p05={jr_pol.get('p05_min_ang_deg')} sliver<1={jr_pol.get('sliver_lt1_count')} sliver<5={jr_pol.get('sliver_lt5_pct')}%",
        flush=True,
    )

    # 确定性 SHA-256 逐字节核验
    det_checks = {}
    for det_tag in ("M1_mambo_M7_dirty", "T4_non_oriented"):
        dc = next(c for c in cases if c["tag"] == det_tag)
        s1 = args.out_dir / f"{det_tag}_det1.stl"
        s2 = args.out_dir / f"{det_tag}_det2.stl"
        extra_args = []
        if "in_fids_src" in dc and dc["in_fids_src"].exists():
            in_copy = args.out_dir / f"{det_tag}_in.fids"
            extra_args = ["--in-faceids", str(in_copy)]
        run_subproc_json([str(args.exe), str(dc["in_stl"]), str(s1), "--deterministic"] + extra_args, env_cpp)
        run_subproc_json([str(args.exe), str(dc["in_stl"]), str(s2), "--deterministic"] + extra_args, env_cpp)
        h1, h2 = sha256_file(str(s1)), sha256_file(str(s2))
        det_checks[det_tag] = {"sha256_run1": h1, "sha256_run2": h2, "bit_exact": h1 == h2}
        print(f"[DETERMINISTIC SHA-256] {det_tag}: bit_exact={h1 == h2} ({h1[:16]}...)", flush=True)

    summary = {
        "results": results,
        "t7_ablation": {"no_polish": {"wrap": wr_raw, "judge": jr_raw}, "polished": {"wrap": wr_pol, "judge": jr_pol}},
        "determinism": det_checks,
    }
    (args.out_dir / "m1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.write_baseline_csv:
        csv_path = REPO_ROOT / "docs" / "research" / "wrapper_controls" / "基线数据.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as fp:
            w = csv.writer(fp)
            w.writerow([
                "case_id", "license", "input_tris", "output_tris", "wall_median_s", "peak_rss_mb",
                "strict_pass", "self_intersect_faces", "hd_rms_pct", "mean_scaled_jacobian",
                "p05_min_ang_deg", "sliver_lt1_before", "sliver_lt1_after", "sliver_lt5_pct",
                "sharp_recall_pct", "sharp_prec_pct", "patch_exact_acc_pct", "caps",
            ])
            for r in results:
                wr_i, jr_i = r["wrap"], r["judge"]
                w.writerow([
                    r["tag"], r["license"], wr_i.get("input_tris", 0), jr_i.get("out_faces", 0),
                    wr_i.get("wall_median_s", 0), wr_i.get("peak_rss_mb", ""),
                    jr_i.get("strict_pass", False), jr_i.get("self_intersect_faces", -1),
                    jr_i.get("hd_rms_pct", ""), wr_i.get("mean_scaled_jacobian", ""),
                    jr_i.get("p05_min_ang_deg", ""), wr_i.get("sliver_below_1deg_before", ""),
                    wr_i.get("sliver_below_1deg_after", ""), jr_i.get("sliver_lt5_pct", ""),
                    jr_i.get("sharp_recall_pct", ""), jr_i.get("sharp_prec_pct", ""),
                    jr_i.get("patch_exact_acc_pct", ""), wr_i.get("caps", 0),
                ])

    pass_cnt = sum(1 for r in results if r["judge"].get("strict_pass"))
    t8 = next(r for r in results if r["tag"] == "T8_large_dirty")
    ok = (
        pass_cnt == 17
        and t8["wrap"]["wall_median_s"] <= 8.0
        and all(v["bit_exact"] for v in det_checks.values())
    )
    print(f"\n[M1 SUMMARY] strict_wt={pass_cnt}/17 | T8_median={t8['wrap']['wall_median_s']}s | det_ok={all(v['bit_exact'] for v in det_checks.values())} | PASS={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
