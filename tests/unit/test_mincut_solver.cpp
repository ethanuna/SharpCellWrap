/// @brief 验证 Persistency+Phase-1 HLPP 与 DinicCSR 基线在确定与随机图上的数学精确等价性（职责标签：core_invariant）。
#include <cstdint>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/detail/mincut_solver.h"

TEST_CASE("MinCutSolver: HandCraftedExactCutAndPersistency", "[core_invariant][mincut]") {
    scw::MinCutProblem p;
    p.node_count = 4;
    p.pinned = {0, 0, 0, 0};
    p.terminal_weight = {100, 5, -4, -100};
    p.edges = {
        {0, 1, 10},
        {1, 2, 3},
        {2, 3, 12},
        {0, 2, 2}
    };

    const auto sol_hlpp = scw::SolveMinCut(p, scw::MinCutSolverKind::PersistencyHlpp);
    const auto sol_pdinic = scw::SolveMinCut(p, scw::MinCutSolverKind::PersistencyDinic);
    const auto sol_dinic = scw::SolveMinCut(p, scw::MinCutSolverKind::DinicCsr);

    REQUIRE(sol_hlpp.cut_value == sol_dinic.cut_value);
    REQUIRE(sol_pdinic.cut_value == sol_dinic.cut_value);
    REQUIRE(sol_hlpp.is_source_side[0] == 1);
    REQUIRE(sol_hlpp.is_source_side[3] == 0);
    // 节点 0 与 3 均满足强持久性条件，应被线性收缩消除
    REQUIRE(sol_hlpp.nodes_contracted_count >= 2);
    REQUIRE(sol_pdinic.nodes_contracted_count == sol_hlpp.nodes_contracted_count);
}

TEST_CASE("MinCutSolver: Randomized3DGridEquivalenceBetweenHlppAndDinic", "[core_invariant][mincut]") {
    std::mt19937 rng(20261221);
    std::uniform_int_distribution<int32_t> cap_dist(1, 50000);
    std::uniform_int_distribution<int64_t> term_dist(-120000, 120000);
    std::uniform_int_distribution<int> pin_dist(0, 19);

    for (int trial = 0; trial < 40; ++trial) {
        const int gx = 4;
        const int gy = 4;
        const int gz = 4;
        const int n = gx * gy * gz;

        scw::MinCutProblem p;
        p.node_count = n;
        p.terminal_weight.resize(static_cast<size_t>(n), 0);
        p.pinned.resize(static_cast<size_t>(n), 0);

        auto idx = [&](int x, int y, int z) { return (z * gy + y) * gx + x; };
        for (int z = 0; z < gz; ++z) {
            for (int y = 0; y < gy; ++y) {
                for (int x = 0; x < gx; ++x) {
                    const int u = idx(x, y, z);
                    const int pr = pin_dist(rng);
                    if (pr == 0) p.pinned[static_cast<size_t>(u)] = 1;
                    else if (pr == 1) p.pinned[static_cast<size_t>(u)] = -1;
                    else p.terminal_weight[static_cast<size_t>(u)] = term_dist(rng);

                    if (x + 1 < gx) p.edges.push_back({u, idx(x + 1, y, z), cap_dist(rng)});
                    if (y + 1 < gy) p.edges.push_back({u, idx(x, y + 1, z), cap_dist(rng)});
                    if (z + 1 < gz) p.edges.push_back({u, idx(x, y, z + 1), cap_dist(rng)});
                }
            }
        }

        const auto sol_hlpp = scw::SolveMinCut(p, scw::MinCutSolverKind::PersistencyHlpp);
        const auto sol_pdinic = scw::SolveMinCut(p, scw::MinCutSolverKind::PersistencyDinic);
        const auto sol_dinic = scw::SolveMinCut(p, scw::MinCutSolverKind::DinicCsr);

        // 强硬约束检验：被固定节点必须严格停留在指定侧
        for (int u = 0; u < n; ++u) {
            if (p.pinned[static_cast<size_t>(u)] > 0) {
                REQUIRE(sol_hlpp.is_source_side[static_cast<size_t>(u)] == 1);
                REQUIRE(sol_pdinic.is_source_side[static_cast<size_t>(u)] == 1);
                REQUIRE(sol_dinic.is_source_side[static_cast<size_t>(u)] == 1);
            } else if (p.pinned[static_cast<size_t>(u)] < 0) {
                REQUIRE(sol_hlpp.is_source_side[static_cast<size_t>(u)] == 0);
                REQUIRE(sol_pdinic.is_source_side[static_cast<size_t>(u)] == 0);
                REQUIRE(sol_dinic.is_source_side[static_cast<size_t>(u)] == 0);
            }
        }

        // 数学等价核心断言：三种求解器的最小割能量逐整数完全相等
        REQUIRE(sol_hlpp.cut_value == sol_dinic.cut_value);
        REQUIRE(sol_pdinic.cut_value == sol_dinic.cut_value);
        REQUIRE(sol_hlpp.nodes_contracted_count + sol_hlpp.nodes_solved_count == static_cast<size_t>(n));
        REQUIRE(sol_pdinic.nodes_contracted_count == sol_hlpp.nodes_contracted_count);
    }
}
