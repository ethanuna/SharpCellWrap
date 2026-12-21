/// @brief 实现 WrapSurface 公开入口参数边界校验并委托内部管线执行。
#include "scw/core/surface_wrapper.h"

#include <cmath>

namespace scw {

namespace detail {
void InitializeGeoRuntime();
WrapReport ExecuteWrapSurface(const SurfaceMesh& raw_input, bool has_input_patch_ids, const WrapOptions& opt);
}  // 命名空间 detail

void InitializeRuntime() {
    detail::InitializeGeoRuntime();
}

WrapReport WrapSurface(
    const SurfaceMesh& input_mesh,
    bool has_input_patch_ids,
    const WrapOptions& options
) {
    auto make_invalid = [&](const std::string& code, const std::string& msg) -> WrapReport {
        WrapReport rep;
        rep.status = StatusCode::InvalidInput;
        rep.status_code = ToStableStatusCode(StatusCode::InvalidInput);
        Diagnostic d;
        d.severity = DiagnosticSeverity::Error;
        d.code = code;
        d.layer = "core";
        d.message = msg;
        rep.diagnostics.push_back(std::move(d));
        return rep;
    };

    if (input_mesh.verts.empty() || input_mesh.tris.empty()) {
        WrapReport rep;
        rep.status = StatusCode::EmptyMesh;
        rep.status_code = ToStableStatusCode(StatusCode::EmptyMesh);
        Diagnostic d;
        d.severity = DiagnosticSeverity::Error;
        d.code = "empty_input";
        d.layer = "core";
        d.message = "输入网格不包含有效顶点或三角形面片。";
        rep.diagnostics.push_back(std::move(d));
        return rep;
    }

    const size_t nv = input_mesh.verts.size();
    for (const auto& v : input_mesh.verts) {
        if (!std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2])) {
            return make_invalid("non_finite_vertex", "输入网格包含 NaN 或 Inf 非有限顶点坐标。");
        }
    }
    for (const auto& t : input_mesh.tris) {
        if (t.vertices[0] >= nv || t.vertices[1] >= nv || t.vertices[2] >= nv) {
            return make_invalid("vertex_index_out_of_range", "输入三角形顶点索引越界。");
        }
    }

    if (options.weld_rel < 0.0 || !std::isfinite(options.weld_rel)) {
        return make_invalid("invalid_weld_rel", "参数 weld_rel 必须为非负有限值。");
    }
    if (options.feature_angle_deg <= 0.0 || options.feature_angle_deg >= 180.0 || !std::isfinite(options.feature_angle_deg)) {
        return make_invalid("invalid_feature_angle", "参数 feature_angle_deg 必须位于 (0, 180) 度区间内。");
    }
    if (options.max_delaunay_rounds < 1 || options.max_steiner_points < 0) {
        return make_invalid("invalid_delaunay_budget", "Delaunay 轮数必须 >= 1 且 Steiner 点预算必须 >= 0。");
    }
    if (options.gap_closure_size < 0.0 || !std::isfinite(options.gap_closure_size)) {
        return make_invalid("invalid_gap_closure_size", "参数 gap_closure_size 必须为非负有限值。");
    }
    if (options.polish_iterations < 1 || options.polish_max_deviation_rel <= 0.0) {
        return make_invalid("invalid_polish_options", "润饰迭代轮数必须 >= 1 且最大几何偏差上限必须 > 0。");
    }
    for (const auto& r : options.contact_rules) {
        if (r.gap_tolerance_rel <= 0.0 || r.gap_tolerance_rel > 0.5 || !std::isfinite(r.gap_tolerance_rel)) {
            return make_invalid("invalid_contact_rule", "防粘连规则 gap_tolerance_rel 必须位于 (0, 0.5] 区间内。");
        }
    }

    return detail::ExecuteWrapSurface(input_mesh, has_input_patch_ids, options);
}

}  // 命名空间 scw
