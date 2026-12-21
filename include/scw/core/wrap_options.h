/// @brief 定义表面包裹参数、防粘连规则、种子点与最小割求解器选择契约。
#ifndef SCW_CORE_WRAP_OPTIONS_H_
#define SCW_CORE_WRAP_OPTIONS_H_

#include <cstdint>
#include <vector>

#include "scw/model/surface_mesh.h"

namespace scw {

/// 薄壁防粘连模式（对标 STAR-CCM+ / Fluent FTM 的 One-Group 与 Two-Group 控制）。
enum class ContactPreventionMode {
    OneGroup = 0,  ///< 同组弯曲/对向薄壁自防粘连
    TwoGroup = 1   ///< 异组部件间狭缝防粘连
};

/// 单条薄壁防粘连规则。
struct ContactPreventionRule {
    ContactPreventionMode mode = ContactPreventionMode::TwoGroup;
    int32_t group_a = 0;
    int32_t group_b = 0;
    double gap_tolerance_rel = 0.02;     ///< 触发防粘连的最大间隙（相对包围盒对角线，范围 (0, 0.5]）
    double min_opposing_angle_deg = 105.0;  ///< OneGroup 触发的最小法向夹角（度，支持非平行弯曲薄壁）
};

/// 流体域或实体域空间种子点角色。
enum class SeedPointRole {
    ExteriorFluid = 0,  ///< 外流场或期望保持开放的空腔种子（硬绑定至汇点 T）
    InteriorSolid = 1   ///< 实体或封闭内腔检查种子（硬绑定至源点 S）
};

/// 空间种子点（坐标单位与输入网格一致）。
struct SeedPoint {
    Vec3 position = {0.0, 0.0, 0.0};
    SeedPointRole role = SeedPointRole::ExteriorFluid;
};

/// 3D 四面体复形 s-t 最小割求解器实现。
enum class MinCutSolverKind {
    PersistencyHlpp = 0,   ///< 上界截断 24-bit 量化 + 精确迭代强持久性图收缩 + Phase-1 HLPP
    DinicCsr = 1,          ///< 对照基线：全图压缩 CSR 前向星 Dinic
    PersistencyDinic = 2   ///< 上界截断 24-bit 量化 + 精确迭代强持久性图收缩 + 虚拟端紧凑 12B Dinic
};

/// WrapSurface 完整参数配置，全部具备安全默认值。
struct WrapOptions {
    // Stage 1-2: 预处理与约束 Delaunay
    double weld_rel = 1.5e-5;                ///< 顶点微焊容差（相对包围盒对角线，>=0）
    double feature_angle_deg = 25.0;         ///< 尖锐 CAD 折边二面角阈值（度，范围 (0, 180)）
    double curved_angle_deg = 5.0;           ///< 曲面高曲率边加密二面角阈值（度）
    double min_split_rel = 8e-4;             ///< 约束边中点细分最小边长下限（相对对角线）
    int max_delaunay_rounds = 5;             ///< 约束恢复最大迭代轮数（>=1）
    int max_steiner_points = 40000;          ///< 允许插入的最大 Steiner 点预算（>=0）
    double cage_margin_rel = 0.15;           ///< 外部封闭笼相对对角线扩展边距（>0）

    // Stage 3: 图割、微缝封堵、防粘连与种子点泄漏诊断
    double gap_closure_size = 0.0;           ///< 可控微缝封堵阈值（输入坐标单位，<=0 表示关闭）
    std::vector<SeedPoint> seed_points;      ///< 可选外域/内域种子点列表
    bool enable_leak_check = false;          ///< 开启基于种子点的纯微缝泄漏路径诊断
    std::vector<ContactPreventionRule> contact_rules;  ///< 可选薄壁防粘连规则列表（优先级高于微缝封堵）
    MinCutSolverKind mincut_solver = MinCutSolverKind::PersistencyDinic;

    // Stage 6: 三层标签继承与独立补洞判据
    double tier2_proj_rel = 0.005;           ///< Tier-2 表面投影最大距离（相对对角线，>0）
    double strict_hole_rel = 0.0015;         ///< 独立补洞距离阈值（相对对角线，>0）

    // 数值与拓扑行为开关
    bool enable_baffle_pruning = true;       ///< 自动剔除悬空零厚度孤立薄片
    bool enable_coord_normalization = true;  ///< 自动归一化至 [-1, 1]^3 保护精确谓词
    bool enable_deterministic = false;       ///< 开启单线程固定种子，保证同平台 SHA-256 逐字节复现

    // Stage 5.5: 特征保持局部重网格润饰与狭长面消除
    bool enable_polish = true;               ///< 开启局部翻转、塌缩、分裂与平滑润饰
    bool polish_preserve_sharp = true;       ///< 润饰期间严格锁定尖锐折边与面组边界
    int polish_iterations = 3;               ///< 润饰迭代轮数（>=1）
    double polish_max_deviation_rel = 0.0012; ///< 顶点最大允许几何偏离（相对对角线，>0）
    double defeature_min_angle_deg = 5.0;    ///< 触发狭长面消除的最小内角阈值（度，范围 (0, 30]）
};

}  // 命名空间 scw

#endif  // SCW_CORE_WRAP_OPTIONS_H_
