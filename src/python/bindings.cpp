/// @brief 实现基于 nanobind (BSD-3) 的零拷贝 NumPy Python 扩展模块 sharpcellwrap._core。
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "scw/core/surface_wrapper.h"

namespace nb = nanobind;

namespace {

/// 聚合输出网格的连续内存缓冲区，通过共享 nb::capsule 维持零拷贝 NumPy 视图生命周期。
struct OwnedMeshBuffers {
    std::vector<double> vertices;
    std::vector<int32_t> faces;
    std::vector<int32_t> patch_ids;
};

using ConstVertsArray = nb::ndarray<nb::numpy, const double, nb::shape<-1, 3>, nb::c_contig>;
using ConstFacesArray = nb::ndarray<nb::numpy, const int32_t, nb::shape<-1, 3>, nb::c_contig>;
using ConstInt1DArray = nb::ndarray<nb::numpy, const int32_t, nb::ndim<1>, nb::c_contig>;

nb::dict WrapSurfaceNumpy(
    ConstVertsArray vertices,
    ConstFacesArray faces,
    std::optional<ConstInt1DArray> patch_ids,
    std::optional<ConstInt1DArray> contact_groups,
    double gap_closure_size,
    double feature_angle_deg,
    bool enable_polish,
    bool enable_deterministic,
    bool enable_leak_check,
    const std::string& mincut_solver,
    const std::vector<std::vector<double>>& exterior_seeds,
    const std::vector<std::vector<double>>& interior_seeds,
    const std::vector<std::vector<double>>& two_group_rules,
    const std::vector<std::vector<double>>& one_group_rules
) {
    scw::SurfaceMesh input;
    const size_t nv = vertices.shape(0);
    const size_t nf = faces.shape(0);
    input.verts.resize(nv);
    const double* v_ptr = vertices.data();
    for (size_t i = 0; i < nv; ++i) {
        input.verts[i] = {v_ptr[3 * i + 0], v_ptr[3 * i + 1], v_ptr[3 * i + 2]};
    }

    const bool has_pids = patch_ids.has_value() && patch_ids->shape(0) == nf;
    const bool has_grps = contact_groups.has_value() && contact_groups->shape(0) == nf;
    const int32_t* f_ptr = faces.data();
    const int32_t* p_ptr = has_pids ? patch_ids->data() : nullptr;
    const int32_t* g_ptr = has_grps ? contact_groups->data() : nullptr;

    input.tris.resize(nf);
    for (size_t i = 0; i < nf; ++i) {
        input.tris[i].vertices = {
            static_cast<uint32_t>(f_ptr[3 * i + 0]),
            static_cast<uint32_t>(f_ptr[3 * i + 1]),
            static_cast<uint32_t>(f_ptr[3 * i + 2])
        };
        input.tris[i].patch_id = has_pids ? p_ptr[i] : 0;
        input.tris[i].contact_group = has_grps ? g_ptr[i] : 0;
    }
    input.ComputeBounds();

    scw::WrapOptions opt;
    opt.gap_closure_size = gap_closure_size;
    opt.feature_angle_deg = feature_angle_deg;
    opt.enable_polish = enable_polish;
    opt.enable_deterministic = enable_deterministic;
    opt.enable_leak_check = enable_leak_check;
    if (mincut_solver == "dinic" || mincut_solver == "dinic_csr") {
        opt.mincut_solver = scw::MinCutSolverKind::DinicCsr;
    } else if (mincut_solver == "hlpp" || mincut_solver == "persistency_hlpp") {
        opt.mincut_solver = scw::MinCutSolverKind::PersistencyHlpp;
    } else {
        opt.mincut_solver = scw::MinCutSolverKind::PersistencyDinic;
    }

    for (const auto& pt : exterior_seeds) {
        if (pt.size() == 3) {
            opt.seed_points.push_back({{pt[0], pt[1], pt[2]}, scw::SeedPointRole::ExteriorFluid});
        }
    }
    for (const auto& pt : interior_seeds) {
        if (pt.size() == 3) {
            opt.seed_points.push_back({{pt[0], pt[1], pt[2]}, scw::SeedPointRole::InteriorSolid});
        }
    }
    for (const auto& r : two_group_rules) {
        if (r.size() >= 3) {
            scw::ContactPreventionRule rule;
            rule.mode = scw::ContactPreventionMode::TwoGroup;
            rule.group_a = static_cast<int32_t>(r[0]);
            rule.group_b = static_cast<int32_t>(r[1]);
            rule.gap_tolerance_rel = r[2];
            opt.contact_rules.push_back(rule);
        }
    }
    for (const auto& r : one_group_rules) {
        if (r.size() >= 2) {
            scw::ContactPreventionRule rule;
            rule.mode = scw::ContactPreventionMode::OneGroup;
            rule.group_a = static_cast<int32_t>(r[0]);
            rule.gap_tolerance_rel = r[1];
            if (r.size() >= 3) rule.min_opposing_angle_deg = r[2];
            opt.contact_rules.push_back(rule);
        }
    }

    scw::WrapReport rep;
    {
        nb::gil_scoped_release release;
        rep = scw::WrapSurface(input, has_pids, opt);
    }

    auto* buf = new OwnedMeshBuffers();
    const size_t out_nv = rep.output_mesh.verts.size();
    const size_t out_nf = rep.output_mesh.tris.size();
    buf->vertices.resize(out_nv * 3);
    for (size_t i = 0; i < out_nv; ++i) {
        buf->vertices[3 * i + 0] = rep.output_mesh.verts[i][0];
        buf->vertices[3 * i + 1] = rep.output_mesh.verts[i][1];
        buf->vertices[3 * i + 2] = rep.output_mesh.verts[i][2];
    }
    buf->faces.resize(out_nf * 3);
    buf->patch_ids.resize(out_nf);
    for (size_t i = 0; i < out_nf; ++i) {
        buf->faces[3 * i + 0] = static_cast<int32_t>(rep.output_mesh.tris[i].vertices[0]);
        buf->faces[3 * i + 1] = static_cast<int32_t>(rep.output_mesh.tris[i].vertices[1]);
        buf->faces[3 * i + 2] = static_cast<int32_t>(rep.output_mesh.tris[i].vertices[2]);
        buf->patch_ids[i] = rep.output_mesh.tris[i].patch_id;
    }

    nb::capsule owner(buf, [](void* ptr) noexcept {
        delete static_cast<OwnedMeshBuffers*>(ptr);
    });

    const size_t v_shape[2] = {out_nv, 3};
    const size_t f_shape[2] = {out_nf, 3};
    const size_t p_shape[1] = {out_nf};

    auto out_verts = nb::ndarray<nb::numpy, double, nb::shape<-1, 3>, nb::c_contig>(
        buf->vertices.data(), 2, v_shape, owner
    );
    auto out_faces = nb::ndarray<nb::numpy, int32_t, nb::shape<-1, 3>, nb::c_contig>(
        buf->faces.data(), 2, f_shape, owner
    );
    auto out_pids = nb::ndarray<nb::numpy, int32_t, nb::ndim<1>, nb::c_contig>(
        buf->patch_ids.data(), 1, p_shape, owner
    );

    nb::dict result;
    result["status_code"] = rep.status_code;
    result["is_geometry_valid"] = rep.IsGeometryValid();
    result["vertices"] = out_verts;
    result["faces"] = out_faces;
    result["patch_ids"] = out_pids;
    result["signed_volume"] = rep.signed_volume;
    result["min_angle_deg"] = rep.min_angle_deg;
    result["mean_min_angle_deg"] = rep.mean_min_angle_deg;
    result["mean_scaled_jacobian"] = rep.mean_scaled_jacobian;
    result["mincut_solver"] = rep.mincut_solver_name;
    result["mincut_nodes_total_count"] = rep.mincut_nodes_total_count;
    result["mincut_nodes_contracted_count"] = rep.mincut_nodes_contracted_count;
    result["mincut_nodes_solved_count"] = rep.mincut_nodes_solved_count;
    result["gap_closure_face_count"] = rep.gap_closure_face_count;
    result["contact_barrier_tet_count"] = rep.contact_barrier_tet_count;
    result["cap_count"] = rep.caps.size();
    result["t_total_seconds"] = rep.timing.total_seconds;
    result["t_stage3_mincut_seconds"] = rep.timing.stage3_mincut_seconds;

    nb::dict leak;
    leak["is_detected"] = rep.leak_path.is_detected;
    leak["bottleneck_width"] = rep.leak_path.bottleneck_width;
    leak["path_step_count"] = rep.leak_path.path_step_count;
    leak["adjacent_patch_ids"] = rep.leak_path.adjacent_patch_ids;
    result["leak_path"] = leak;

    return result;
}

}  // 命名空间

NB_MODULE(_core, m) {
    m.doc() = "SharpCellWrap C++17 零拷贝 NumPy 扩展模块（MIT / BSD-3 nanobind）";
    m.def(
        "wrap_surface",
        &WrapSurfaceNumpy,
        nb::arg("vertices"),
        nb::arg("faces"),
        nb::arg("patch_ids") = nb::none(),
        nb::arg("contact_groups") = nb::none(),
        nb::arg("gap_closure_size") = 0.0,
        nb::arg("feature_angle_deg") = 25.0,
        nb::arg("enable_polish") = true,
        nb::arg("enable_deterministic") = false,
        nb::arg("enable_leak_check") = false,
        nb::arg("mincut_solver") = "persistency_dinic",
        nb::arg("exterior_seeds") = std::vector<std::vector<double>>{},
        nb::arg("interior_seeds") = std::vector<std::vector<double>>{},
        nb::arg("two_group_rules") = std::vector<std::vector<double>>{},
        nb::arg("one_group_rules") = std::vector<std::vector<double>>{},
        "以零拷贝 NumPy 接口执行水密表面包裹并返回结构化诊断字典。"
    );
}
