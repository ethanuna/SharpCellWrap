/// @brief 实现 SharpCellWrap 无头命令行程序（支持包裹、种子点泄漏检测、微缝封堵、防粘连、多格式导出与自检）。
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "scw/core/surface_wrapper.h"
#include "scw/io/mesh_io.h"

namespace {

void PrintUsage() {
    std::cout
        << "用法:\n"
        << "  sharpcellwrap --selftest\n"
        << "  sharpcellwrap <input.stl> <output.stl> [选项]\n\n"
        << "主要选项:\n"
        << "  --in-faceids <path.fids>         读取每面 int32 持久边界标签\n"
        << "  --in-groups <path.fids>          读取每面 int32 防粘连分组编号\n"
        << "  --patch-names <path.scwmap>      读取 `patch_id name` 名称映射表\n"
        << "  --out-faceids <path.fids>        写出包裹后每面 patch_id\n"
        << "  --out-caps <path.json>           写出补洞与泄漏路径诊断清单\n"
        << "  --out-vtp <path.vtp>             写出 PhysicsNeMo/VTK PolyData (.vtp)\n"
        << "  --out-openfoam-stl <path.stl>    写出 OpenFOAM 多 solid 命名 ASCII STL\n"
        << "  --seed-point <ext|int:x,y,z>     添加外流场或内腔空间种子点（可多次指定）\n"
        << "  --leak-check                     启用基于种子点的纯微缝泄漏路径检测\n"
        << "  --gap-closure-size <val>         启用微缝可控封堵尺寸（输入坐标单位）\n"
        << "  --one-group <g:tol[:deg]>        添加 One-Group 弯曲薄壁自防粘连规则\n"
        << "  --two-group <ga:gb:tol>          添加 Two-Group 异组薄壁防粘连规则\n"
        << "  --mincut-solver <persistency_dinic|hlpp|dinic> 选择图割求解器（默认 persistency_dinic）\n"
        << "  --feature-angle <deg>            尖锐折边二面角阈值（默认 25）\n"
        << "  --strict-hole-rel <ratio>        独立补洞相对对角线容差（默认 0.0015）\n"
        << "  --no-polish                      禁用 Stage 5.5 润饰与狭长面消除\n"
        << "  --no-baffle-prune                禁用悬空零厚度孤立薄片自动剔除\n"
        << "  --deterministic                  启用单线程固定种子 SHA-256 逐字节复现模式\n"
        << "  --help                           显示本帮助信息\n";
}

bool ParseSeedPointArg(const std::string& spec, scw::SeedPoint& out) {
    const size_t colon = spec.find(':');
    if (colon == std::string::npos) return false;
    const std::string role_str = spec.substr(0, colon);
    if (role_str == "ext" || role_str == "exterior") {
        out.role = scw::SeedPointRole::ExteriorFluid;
    } else if (role_str == "int" || role_str == "interior") {
        out.role = scw::SeedPointRole::InteriorSolid;
    } else {
        return false;
    }
    std::string coords = spec.substr(colon + 1);
    for (char& ch : coords) {
        if (ch == ',') ch = ' ';
    }
    std::istringstream iss(coords);
    if (!(iss >> out.position[0] >> out.position[1] >> out.position[2])) return false;
    return std::isfinite(out.position[0]) && std::isfinite(out.position[1]) && std::isfinite(out.position[2]);
}

bool ParseContactRuleArg(const std::string& spec, scw::ContactPreventionMode mode, scw::ContactPreventionRule& out) {
    out.mode = mode;
    std::string s = spec;
    for (char& ch : s) {
        if (ch == ':') ch = ' ';
    }
    std::istringstream iss(s);
    if (mode == scw::ContactPreventionMode::TwoGroup) {
        return static_cast<bool>(iss >> out.group_a >> out.group_b >> out.gap_tolerance_rel);
    }
    if (!(iss >> out.group_a >> out.gap_tolerance_rel)) return false;
    double deg = 105.0;
    if (iss >> deg) out.min_opposing_angle_deg = deg;
    return true;
}

int RunBuiltinSelftest() {
    scw::InitializeRuntime();
    auto make_dirty_cube = [](const scw::Vec3& offset) {
        scw::SurfaceMesh cube;
        auto add_grid_face = [&](int axis, double sign_val, int32_t pid, bool drop_center_hole) {
            const int n = 4;
            const uint32_t base = static_cast<uint32_t>(cube.verts.size());
            for (int i = 0; i <= n; ++i) {
                for (int j = 0; j <= n; ++j) {
                    const double u = -0.5 + static_cast<double>(i) / n;
                    const double v = -0.5 + static_cast<double>(j) / n;
                    scw::Vec3 p{0.0, 0.0, 0.0};
                    if (axis == 0) p = {sign_val * 0.5, u, v};
                    else if (axis == 1) p = {u, sign_val * 0.5, v};
                    else p = {u, v, sign_val * 0.5};
                    cube.verts.push_back(p + offset);
                }
            }
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    if (drop_center_hole && i >= 1 && i <= 2 && j >= 1 && j <= 2) continue;
                    const uint32_t a = base + static_cast<uint32_t>(i * (n + 1) + j);
                    const uint32_t b = base + static_cast<uint32_t>((i + 1) * (n + 1) + j);
                    const uint32_t c = base + static_cast<uint32_t>((i + 1) * (n + 1) + (j + 1));
                    const uint32_t d = base + static_cast<uint32_t>(i * (n + 1) + (j + 1));
                    scw::Vec3 n_out{0.0, 0.0, 0.0};
                    n_out[axis] = sign_val;
                    const scw::Vec3 cr = scw::Cross(cube.verts[b] - cube.verts[a], cube.verts[c] - cube.verts[a]);
                    if (scw::Dot(cr, n_out) > 0.0) {
                        cube.tris.push_back({{a, b, c}, pid, 0});
                        cube.tris.push_back({{a, c, d}, pid, 0});
                    } else {
                        cube.tris.push_back({{a, c, b}, pid, 0});
                        cube.tris.push_back({{a, d, c}, pid, 0});
                    }
                }
            }
        };
        add_grid_face(2, -1.0, 0, false);
        add_grid_face(1, -1.0, 1, false);
        add_grid_face(0, 1.0, 2, false);
        add_grid_face(1, 1.0, 3, false);
        add_grid_face(0, -1.0, 4, false);
        add_grid_face(2, 1.0, 5, true);
        for (size_t i = 0; i < cube.tris.size(); ++i) {
            if (i % 10 != 0) std::swap(cube.tris[i].vertices[1], cube.tris[i].vertices[2]);
        }
        const uint32_t qb = static_cast<uint32_t>(cube.verts.size());
        cube.verts.push_back(scw::Vec3{-0.9, -0.9, 0.0} + offset);
        cube.verts.push_back(scw::Vec3{0.9, -0.9, 0.0} + offset);
        cube.verts.push_back(scw::Vec3{0.9, 0.9, 0.0} + offset);
        cube.verts.push_back(scw::Vec3{-0.9, 0.9, 0.0} + offset);
        cube.tris.push_back({{qb, qb + 1, qb + 2}, -1, 0});
        cube.tris.push_back({{qb, qb + 2, qb + 3}, -1, 0});
        cube.ComputeBounds();
        return cube;
    };

    scw::WrapOptions opt;
    opt.enable_deterministic = true;
    const auto wr = scw::WrapSurface(make_dirty_cube({0.0, 0.0, 0.0}), true, opt);
    if (!wr.IsGeometryValid() || std::abs(wr.signed_volume - 1.0) > 0.05 || wr.caps.empty()) {
        std::cerr << "FAIL selftest unit_cube: status=" << wr.status_code << " vol=" << wr.signed_volume << "\n";
        return 1;
    }

    const auto wr_big = scw::WrapSurface(make_dirty_cube({1e6, -2e6, 5e5}), true, opt);
    if (!wr_big.IsGeometryValid()) {
        std::cerr << "FAIL selftest large_coord: status=" << wr_big.status_code << "\n";
        return 2;
    }

    std::cout << "{\"selftest\":\"PASS\",\"status_code\":\"" << wr.status_code
              << "\",\"output_tris\":" << wr.output_mesh.tris.size()
              << ",\"signed_volume\":" << std::fixed << std::setprecision(4) << wr.signed_volume
              << ",\"pruned_baffles\":" << wr.pruned_baffle_count
              << ",\"caps\":" << wr.caps.size()
              << ",\"mincut_contracted\":" << wr.mincut_nodes_contracted_count
              << ",\"mincut_solved\":" << wr.mincut_nodes_solved_count
              << ",\"large_coord_ok\":true}\n" << std::flush;
    std::fflush(stdout);
    return 0;
}

}  // 命名空间

int main(int argc, char** argv) {
    if (argc < 2) {
        PrintUsage();
        return 1;
    }

    std::string in_stl;
    std::string out_stl;
    std::string in_fids;
    std::string in_groups;
    std::string patch_names_path;
    std::string out_fids;
    std::string out_caps;
    std::string out_vtp;
    std::string out_openfoam_stl;
    scw::WrapOptions opt;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "错误：参数 " << flag << " 缺少取值。\n";
                std::exit(2);
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            PrintUsage();
            return 0;
        } else if (arg == "--selftest") {
            return RunBuiltinSelftest();
        } else if (arg == "--in-faceids") {
            in_fids = need_val("--in-faceids");
        } else if (arg == "--in-groups") {
            in_groups = need_val("--in-groups");
        } else if (arg == "--patch-names") {
            patch_names_path = need_val("--patch-names");
        } else if (arg == "--out-faceids") {
            out_fids = need_val("--out-faceids");
        } else if (arg == "--out-caps") {
            out_caps = need_val("--out-caps");
        } else if (arg == "--out-vtp") {
            out_vtp = need_val("--out-vtp");
        } else if (arg == "--out-openfoam-stl") {
            out_openfoam_stl = need_val("--out-openfoam-stl");
        } else if (arg == "--seed-point") {
            scw::SeedPoint sp;
            if (!ParseSeedPointArg(need_val("--seed-point"), sp)) {
                std::cerr << "错误：--seed-point 格式应为 ext:x,y,z 或 int:x,y,z。\n";
                return 2;
            }
            opt.seed_points.push_back(sp);
        } else if (arg == "--leak-check") {
            opt.enable_leak_check = true;
        } else if (arg == "--gap-closure-size") {
            opt.gap_closure_size = std::stod(need_val("--gap-closure-size"));
        } else if (arg == "--one-group") {
            scw::ContactPreventionRule rule;
            if (!ParseContactRuleArg(need_val("--one-group"), scw::ContactPreventionMode::OneGroup, rule)) {
                std::cerr << "错误：--one-group 格式应为 g:tol[:deg]。\n";
                return 2;
            }
            opt.contact_rules.push_back(rule);
        } else if (arg == "--two-group") {
            scw::ContactPreventionRule rule;
            if (!ParseContactRuleArg(need_val("--two-group"), scw::ContactPreventionMode::TwoGroup, rule)) {
                std::cerr << "错误：--two-group 格式应为 ga:gb:tol。\n";
                return 2;
            }
            opt.contact_rules.push_back(rule);
        } else if (arg == "--mincut-solver") {
            const std::string val = need_val("--mincut-solver");
            if (val == "hlpp") opt.mincut_solver = scw::MinCutSolverKind::PersistencyHlpp;
            else if (val == "dinic") opt.mincut_solver = scw::MinCutSolverKind::DinicCsr;
            else if (val == "persistency_dinic" || val == "pdinic") opt.mincut_solver = scw::MinCutSolverKind::PersistencyDinic;
            else {
                std::cerr << "错误：未知图割求解器 " << val << "（支持 persistency_dinic、hlpp 或 dinic）。\n";
                return 2;
            }
        } else if (arg == "--feature-angle") {
            opt.feature_angle_deg = std::stod(need_val("--feature-angle"));
        } else if (arg == "--strict-hole-rel") {
            opt.strict_hole_rel = std::stod(need_val("--strict-hole-rel"));
        } else if (arg == "--no-polish") {
            opt.enable_polish = false;
        } else if (arg == "--no-baffle-prune") {
            opt.enable_baffle_pruning = false;
        } else if (arg == "--deterministic") {
            opt.enable_deterministic = true;
        } else if (!arg.empty() && arg[0] == '-') {
            std::cerr << "错误：未知命令行参数 " << arg << "\n";
            return 2;
        } else if (in_stl.empty()) {
            in_stl = arg;
        } else if (out_stl.empty()) {
            out_stl = arg;
        } else {
            std::cerr << "错误：多余的位置参数 " << arg << "\n";
            return 2;
        }
    }

    if (in_stl.empty() || out_stl.empty()) {
        std::cerr << "错误：必须提供输入 STL 与输出 STL 路径。\n";
        return 2;
    }

    std::vector<scw::Diagnostic> io_diags;
    scw::SurfaceMesh mesh;
    std::vector<std::string> solid_names;
    if (scw::ReadStlMesh(in_stl, mesh, io_diags, &solid_names) != scw::StatusCode::Ok) {
        for (const auto& d : io_diags) std::cerr << "[" << d.code << "] " << d.message << "\n";
        return 3;
    }

    std::map<int32_t, std::string> patch_names;
    for (size_t i = 0; i < solid_names.size(); ++i) {
        patch_names[static_cast<int32_t>(i)] = solid_names[i];
    }

    bool has_patch_ids = (solid_names.size() > 1);
    if (!in_fids.empty()) {
        std::vector<int32_t> fids;
        if (scw::ReadInt32Sidecar(in_fids, fids, io_diags) != scw::StatusCode::Ok || fids.size() != mesh.tris.size()) {
            std::cerr << "错误：--in-faceids 行数与输入网格三角形数不一致。\n";
            return 3;
        }
        for (size_t i = 0; i < fids.size(); ++i) mesh.tris[i].patch_id = fids[i];
        has_patch_ids = true;
    }
    if (!in_groups.empty()) {
        std::vector<int32_t> grps;
        if (scw::ReadInt32Sidecar(in_groups, grps, io_diags) != scw::StatusCode::Ok || grps.size() != mesh.tris.size()) {
            std::cerr << "错误：--in-groups 行数与输入网格三角形数不一致。\n";
            return 3;
        }
        for (size_t i = 0; i < grps.size(); ++i) mesh.tris[i].contact_group = grps[i];
    }
    if (!patch_names_path.empty()) {
        std::map<int32_t, std::string> mapped;
        if (scw::ReadPatchNameMap(patch_names_path, mapped, io_diags) == scw::StatusCode::Ok) {
            for (const auto& kv : mapped) patch_names[kv.first] = kv.second;
        }
    }

    const scw::WrapReport rep = scw::WrapSurface(mesh, has_patch_ids, opt);
    if (!rep.IsGeometryValid()) {
        std::cerr << "包裹失败 [" << rep.status_code << "]\n";
        for (const auto& d : rep.diagnostics) std::cerr << "  [" << d.code << "] " << d.message << "\n";
        return 4;
    }

    // 附属输出与核心几何结果解耦：记录每个导出失败，但不掩盖核心几何统计
    std::vector<scw::Diagnostic> export_diags;
    bool export_ok = true;
    if (scw::WriteBinaryStl(out_stl, rep.output_mesh, export_diags) != scw::StatusCode::Ok) export_ok = false;
    if (!out_fids.empty()) {
        std::vector<int32_t> pids(rep.output_mesh.tris.size());
        for (size_t i = 0; i < rep.output_mesh.tris.size(); ++i) pids[i] = rep.output_mesh.tris[i].patch_id;
        if (scw::WriteInt32Sidecar(out_fids, pids, export_diags) != scw::StatusCode::Ok) export_ok = false;
    }
    if (!out_caps.empty()) {
        if (scw::WriteCapsJson(out_caps, rep, patch_names, export_diags) != scw::StatusCode::Ok) export_ok = false;
    }
    if (!out_vtp.empty()) {
        if (scw::WritePhysicsNeMoVtp(out_vtp, rep.output_mesh, export_diags) != scw::StatusCode::Ok) export_ok = false;
    }
    if (!out_openfoam_stl.empty()) {
        if (scw::WriteOpenFoamMultiSolidStl(out_openfoam_stl, rep.output_mesh, patch_names, export_diags) != scw::StatusCode::Ok) {
            export_ok = false;
        }
    }

    std::cout << std::fixed << std::setprecision(4)
              << "{\"status_code\":\"" << rep.status_code << "\""
              << ",\"input_tris\":" << rep.input_triangle_count
              << ",\"output_tris\":" << rep.output_mesh.tris.size()
              << ",\"delaunay_tets\":" << rep.delaunay_tet_count
              << ",\"mincut_solver\":\"" << rep.mincut_solver_name << "\""
              << ",\"mincut_contracted\":" << rep.mincut_nodes_contracted_count
              << ",\"mincut_solved\":" << rep.mincut_nodes_solved_count
              << ",\"gap_closure_faces\":" << rep.gap_closure_face_count
              << ",\"contact_barriers\":" << rep.contact_barrier_tet_count
              << ",\"leak_detected\":" << (rep.leak_path.is_detected ? "true" : "false")
              << ",\"leak_bottleneck_width\":" << rep.leak_path.bottleneck_width
              << ",\"caps\":" << rep.caps.size()
              << ",\"signed_volume\":" << rep.signed_volume
              << ",\"min_angle_deg\":" << rep.min_angle_deg
              << ",\"mean_min_angle_deg\":" << rep.mean_min_angle_deg
              << ",\"mean_scaled_jacobian\":" << rep.mean_scaled_jacobian
              << ",\"sliver_below_1deg_before\":" << rep.polish.sliver_below_1deg_before_count
              << ",\"sliver_below_1deg_after\":" << rep.polish.sliver_below_1deg_after_count
              << ",\"sliver_below_5deg_before\":" << rep.polish.sliver_below_5deg_before_count
              << ",\"sliver_below_5deg_after\":" << rep.polish.sliver_below_5deg_after_count
              << ",\"t_stage1_s\":" << rep.timing.stage1_seconds
              << ",\"t_stage2_s\":" << rep.timing.stage2_seconds
              << ",\"t_stage3_wv_s\":" << rep.timing.stage3_winding_vis_seconds
              << ",\"t_stage3_wt_s\":" << rep.timing.stage3_weights_seconds
              << ",\"t_stage3_mc_s\":" << rep.timing.stage3_mincut_seconds
              << ",\"t_stage45_s\":" << rep.timing.stage45_seconds
              << ",\"t_polish_s\":" << rep.timing.stage55_polish_seconds
              << ",\"t_stage6_s\":" << rep.timing.stage6_seconds
              << ",\"t_total_s\":" << rep.timing.total_seconds
              << ",\"export_ok\":" << (export_ok ? "true" : "false")
              << "}\n" << std::flush;
    std::fflush(stdout);

    if (!export_ok) {
        for (const auto& d : export_diags) std::cerr << "[" << d.code << "] " << d.message << "\n";
        return 5;
    }
    return 0;
}
