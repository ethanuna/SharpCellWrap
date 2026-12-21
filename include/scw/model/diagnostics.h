/// @brief 定义结构化错误状态码、诊断条目、补洞/泄漏事实与包裹总报告。
#ifndef SCW_MODEL_DIAGNOSTICS_H_
#define SCW_MODEL_DIAGNOSTICS_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "scw/model/surface_mesh.h"

namespace scw {

/// 程序级错误状态码，供 C++ 调用方分支判断（禁止解析自然语言消息）。
enum class StatusCode {
    Ok = 0,
    InvalidInput = 1,
    EmptyMesh = 2,
    IoError = 3,
    TopologyFailure = 4,
    SelfIntersectionResidual = 5,
    LeakDetected = 6,
    InternalError = 7
};

/// 返回与 StatusCode 一一对应的稳定 snake_case 协议状态码字符串。
[[nodiscard]] const char* ToStableStatusCode(StatusCode code);

/// 诊断严重级别。
enum class DiagnosticSeverity {
    Info = 0,
    Warning = 1,
    Error = 2
};

/// 面向程序审计与人工排障分离的结构化诊断条目。
struct Diagnostic {
    DiagnosticSeverity severity = DiagnosticSeverity::Info;
    std::string code;          ///< 稳定 snake_case 机器诊断码
    std::string layer;         ///< 所属分层："io"、"core" 或 "export"
    std::string message;       ///< 中文可读排障说明（仅供人读）
    size_t affected_count = 0;
    size_t reference_count = 0;
    double threshold_value = 0.0;
    std::string unit;
};

/// 单个补洞连通片（Tier 3）的几何与邻接事实。
struct CapInfo {
    int32_t cap_id = 10000;
    size_t triangle_count = 0;
    double area = 0.0;
    double area_ratio = 0.0;
    double planarity = 0.0;
    Vec3 mean_normal = {0.0, 0.0, 1.0};
    Vec3 centroid = {0.0, 0.0, 0.0};
    Vec3 relative_position = {0.5, 0.5, 0.5};
    std::vector<int32_t> adjacent_patch_ids;
};

/// 种子点泄漏路径诊断事实（不穿过输入原始面片的纯微缝最短/最宽泄漏通道）。
struct LeakPathInfo {
    bool is_detected = false;
    double bottleneck_width = 0.0;         ///< 泄漏瓶颈处估算宽度（输入坐标单位）
    size_t path_step_count = 0;            ///< 跨越的四面体步数
    std::vector<Vec3> path_points;         ///< 泄漏路径三维折线坐标（世界坐标）
    std::vector<int32_t> adjacent_patch_ids;  ///< 瓶颈附近涉及的原始面组编号
};

/// Stage 5.5 特征保持局部重网格润饰与狭长面消除统计。
struct PolishReport {
    size_t edge_flip_count = 0;
    size_t edge_collapse_count = 0;
    size_t edge_split_count = 0;
    size_t vertex_smooth_count = 0;
    size_t defeature_fix_count = 0;
    size_t si_rollback_count = 0;
    double min_angle_before_deg = 0.0;
    double min_angle_after_deg = 0.0;
    double mean_min_angle_before_deg = 0.0;
    double mean_min_angle_after_deg = 0.0;
    double mean_scaled_jacobian_before = 0.0;
    double mean_scaled_jacobian_after = 0.0;
    size_t sliver_below_1deg_before_count = 0;
    size_t sliver_below_1deg_after_count = 0;
    size_t sliver_below_5deg_before_count = 0;
    size_t sliver_below_5deg_after_count = 0;
};

/// 各算法子阶段墙钟耗时（单位：秒）。
struct StageTimingSeconds {
    double stage1_seconds = 0.0;
    double stage2_seconds = 0.0;
    double stage3_winding_vis_seconds = 0.0;
    double stage3_weights_seconds = 0.0;
    double stage3_mincut_seconds = 0.0;
    double stage45_seconds = 0.0;
    double stage55_polish_seconds = 0.0;
    double stage6_seconds = 0.0;
    double total_seconds = 0.0;
};

/// WrapSurface 完整返回报告。
/// 契约：仅当 status == StatusCode::Ok 或 StatusCode::LeakDetected 时 output_mesh 保证为有效水密闭合网格；
/// 其余失败状态下 output_mesh 保证为空且 diagnostics 至少含一条 Error 级记录。
struct WrapReport {
    StatusCode status = StatusCode::InternalError;
    std::string status_code = "internal_error";
    std::vector<Diagnostic> diagnostics;
    SurfaceMesh output_mesh;

    // 坐标归一化参数
    Vec3 norm_origin = {0.0, 0.0, 0.0};
    double norm_scale = 1.0;

    // 输入与前处理统计
    size_t input_vertex_count = 0;
    size_t input_triangle_count = 0;
    size_t clean_vertex_count = 0;
    size_t clean_triangle_count = 0;
    size_t orient_component_count = 0;
    size_t orient_mst_flip_count = 0;
    size_t orient_visibility_flip_count = 0;
    size_t pruned_baffle_count = 0;

    // 共细化与 3D Delaunay 统计
    size_t arrangement_vertex_count = 0;
    size_t arrangement_triangle_count = 0;
    size_t delaunay_vertex_count = 0;
    size_t delaunay_tet_count = 0;
    size_t steiner_added_count = 0;
    int delaunay_round_count = 0;
    double sharp_edge_recovery_ratio = 1.0;
    double face_recovery_ratio = 1.0;

    // Stage 3 最小割、微缝封堵、防粘连与泄漏检测统计
    std::string mincut_solver_name = "persistency_hlpp";
    size_t mincut_nodes_total_count = 0;
    size_t mincut_nodes_contracted_count = 0;
    size_t mincut_nodes_solved_count = 0;
    size_t gap_closure_face_count = 0;
    size_t contact_barrier_tet_count = 0;
    LeakPathInfo leak_path;

    // Stage 4/5 2-流形与 float32 自交护栏统计
    size_t manifold_pass_count = 0;
    size_t nm_edge_flip_count = 0;
    size_t nm_vertex_flip_count = 0;
    size_t float32_peel_count = 0;

    // Stage 6 标签继承与拓扑/质量事实
    size_t tier1_exact_count = 0;
    size_t tier2_projected_count = 0;
    size_t tier3_cap_count = 0;
    size_t boundary_edge_count = 0;
    size_t non_manifold_edge_count = 0;
    size_t same_orientation_edge_count = 0;
    double signed_volume = 0.0;
    double min_angle_deg = 0.0;
    double mean_min_angle_deg = 0.0;
    double mean_scaled_jacobian = 0.0;

    std::vector<CapInfo> caps;
    PolishReport polish;
    StageTimingSeconds timing;

    [[nodiscard]] bool IsGeometryValid() const {
        return (status == StatusCode::Ok || status == StatusCode::LeakDetected) &&
               !output_mesh.tris.empty() &&
               boundary_edge_count == 0 &&
               non_manifold_edge_count == 0 &&
               same_orientation_edge_count == 0 &&
               signed_volume > 0.0;
    }
};

}  // 命名空间 scw

#endif  // SCW_MODEL_DIAGNOSTICS_H_
