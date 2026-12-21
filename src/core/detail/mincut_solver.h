/// @brief 声明 3D 四面体复形 s-t 最小割统一求解接口（Persistency+HLPP 与 DinicCSR 基线）。
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "scw/core/wrap_options.h"

namespace scw {

/// 无向边定义（容量经 24-bit 上界截断量化，满足 0 < capacity <= (1 << 29)）。
struct MinCutEdge {
    int32_t u = 0;
    int32_t v = 0;
    int32_t capacity = 0;
};

/// 最小割求解问题输入。
/// terminal_weight[u] > 0 表示源点到 u 的容量，小于 0 表示 u 到汇点的容量。
/// pinned[u]：+1 强制归属源侧 S，-1 强制归属汇侧 T，0 表示自由变量。
struct MinCutProblem {
    int32_t node_count = 0;
    std::vector<int64_t> terminal_weight;
    std::vector<int8_t> pinned;
    std::vector<MinCutEdge> edges;
};

/// 最小割求解输出结果。
struct MinCutSolution {
    std::vector<uint8_t> is_source_side;  ///< 1 表示归属源侧 S（实体内），0 表示归属汇侧 T（外流场）
    int64_t cut_value = 0;                ///< 实际割值（用于等价核对与单测断言）
    size_t nodes_total_count = 0;
    size_t nodes_contracted_count = 0;
    size_t nodes_solved_count = 0;
};

/// 计算给定源/汇划分下的精确 s-t 割能量（用于等价核对，不计入固定端无限权）。
[[nodiscard]] int64_t EvaluateCutEnergy(
    const MinCutProblem& problem,
    const std::vector<uint8_t>& is_source_side
);

/// 求解最小割；依据 solver_kind 分发至 Persistency+Phase-1 HLPP 或 DinicCSR 基线。
[[nodiscard]] MinCutSolution SolveMinCut(
    const MinCutProblem& problem,
    MinCutSolverKind solver_kind
);

}  // 命名空间 scw
