/// @brief 实现纯 MIT 精确迭代强持久性图收缩、Phase-1 HLPP（Gap+Global Relabeling）与 DinicCSR 基线。
#include "core/detail/mincut_solver.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <vector>

namespace scw {

namespace {

constexpr int64_t kDinicInfCap = 1000000000000000LL;

struct CompactArc {
    int32_t to = 0;
    int32_t rev = 0;
    int32_t cap = 0;
};

/// 构建自由活跃子图上的 Phase-1 HLPP（Highest-Label Preflow-Push + Gap + Global Relabeling）。
/// 依据 Goldberg-Tarjan / Cherkassky-Goldberg 定理，仅需 Phase-1 即可通过汇点反向 BFS 得到精确最小割。
void SolveActiveSubgraphHlpp(
    int32_t n_active,
    const std::vector<uint32_t>& head,
    std::vector<CompactArc>& arcs,
    std::vector<int64_t>& excess,
    std::vector<int64_t>& sink_cap,
    std::vector<uint8_t>& active_is_source
) {
    active_is_source.assign(static_cast<size_t>(n_active), 0);
    if (n_active <= 0) {
        return;
    }

    bool any_excess = false;
    bool any_sink = false;
    for (int32_t u = 0; u < n_active; ++u) {
        if (excess[static_cast<size_t>(u)] > 0) any_excess = true;
        if (sink_cap[static_cast<size_t>(u)] > 0) any_sink = true;
    }
    if (!any_excess) {
        return;  // 全部归属汇侧 T
    }
    if (!any_sink) {
        std::fill(active_is_source.begin(), active_is_source.end(), 1);
        return;  // 全部归属源侧 S
    }

    const int32_t N = n_active;
    std::vector<int32_t> height(static_cast<size_t>(N), N);
    std::vector<uint32_t> cur(static_cast<size_t>(N), 0);
    std::vector<int32_t> height_count(static_cast<size_t>(N) + 1, 0);

    // 活跃节点按高度分桶（侵入式单链表，零动态分配）
    std::vector<int32_t> active_head(static_cast<size_t>(N), -1);
    std::vector<int32_t> active_next(static_cast<size_t>(N), -1);
    std::vector<uint8_t> in_active(static_cast<size_t>(N), 0);

    // 全量节点按高度分桶（侵入式双链表，保证 Gap Relabeling 摊还 O(1)）
    std::vector<int32_t> gap_head(static_cast<size_t>(N), -1);
    std::vector<int32_t> gap_prev(static_cast<size_t>(N), -1);
    std::vector<int32_t> gap_next(static_cast<size_t>(N), -1);

    std::vector<int32_t> bfs_q(static_cast<size_t>(N), 0);
    int32_t max_active_h = 0;
    int32_t max_present_h = 0;

    auto push_active = [&](int32_t u, int32_t h) {
        if (in_active[static_cast<size_t>(u)] || h >= N) return;
        in_active[static_cast<size_t>(u)] = 1;
        active_next[static_cast<size_t>(u)] = active_head[static_cast<size_t>(h)];
        active_head[static_cast<size_t>(h)] = u;
        if (h > max_active_h) max_active_h = h;
    };

    auto gap_insert = [&](int32_t u, int32_t h) {
        int32_t old_head = gap_head[static_cast<size_t>(h)];
        gap_prev[static_cast<size_t>(u)] = -1;
        gap_next[static_cast<size_t>(u)] = old_head;
        if (old_head != -1) {
            gap_prev[static_cast<size_t>(old_head)] = u;
        }
        gap_head[static_cast<size_t>(h)] = u;
        ++height_count[static_cast<size_t>(h)];
        if (h > max_present_h) max_present_h = h;
    };

    auto gap_remove = [&](int32_t u, int32_t h) {
        int32_t p = gap_prev[static_cast<size_t>(u)];
        int32_t nx = gap_next[static_cast<size_t>(u)];
        if (p != -1) {
            gap_next[static_cast<size_t>(p)] = nx;
        } else {
            gap_head[static_cast<size_t>(h)] = nx;
        }
        if (nx != -1) {
            gap_prev[static_cast<size_t>(nx)] = p;
        }
        gap_prev[static_cast<size_t>(u)] = -1;
        gap_next[static_cast<size_t>(u)] = -1;
        --height_count[static_cast<size_t>(h)];
    };

    auto global_relabel = [&]() {
        std::fill(height.begin(), height.end(), N);
        std::fill(height_count.begin(), height_count.end(), 0);
        std::fill(active_head.begin(), active_head.end(), -1);
        std::fill(in_active.begin(), in_active.end(), 0);
        std::fill(gap_head.begin(), gap_head.end(), -1);
        max_active_h = 0;
        max_present_h = 0;

        for (int32_t u = 0; u < N; ++u) {
            cur[static_cast<size_t>(u)] = head[static_cast<size_t>(u)];
        }

        size_t qh = 0;
        size_t qt = 0;
        for (int32_t u = 0; u < N; ++u) {
            if (sink_cap[static_cast<size_t>(u)] > 0) {
                height[static_cast<size_t>(u)] = 1;
                gap_insert(u, 1);
                if (excess[static_cast<size_t>(u)] > 0) {
                    push_active(u, 1);
                }
                bfs_q[qt++] = u;
            }
        }

        while (qh < qt) {
            int32_t v = bfs_q[qh++];
            int32_t next_h = height[static_cast<size_t>(v)] + 1;
            if (next_h >= N) continue;
            uint32_t beg = head[static_cast<size_t>(v)];
            uint32_t end = head[static_cast<size_t>(v) + 1];
            for (uint32_t ei = beg; ei < end; ++ei) {
                const CompactArc& e = arcs[ei];
                int32_t u = e.to;
                if (height[static_cast<size_t>(u)] == N && arcs[static_cast<size_t>(e.rev)].cap > 0) {
                    height[static_cast<size_t>(u)] = next_h;
                    gap_insert(u, next_h);
                    if (excess[static_cast<size_t>(u)] > 0) {
                        push_active(u, next_h);
                    }
                    bfs_q[qt++] = u;
                }
            }
        }
    };

    // 稀疏 3D 四面体图上加快 Global Relabel 频率（每 2*n + m/2 次扫描刷新精确距离标号）
    const int64_t relabel_threshold = std::max<int64_t>(
        2048,
        static_cast<int64_t>(2) * static_cast<int64_t>(N) + static_cast<int64_t>(arcs.size()) / 2
    );
    int64_t relabel_work = 0;

    global_relabel();

    while (max_active_h > 0) {
        int32_t u = active_head[static_cast<size_t>(max_active_h)];
        if (u == -1) {
            --max_active_h;
            continue;
        }
        active_head[static_cast<size_t>(max_active_h)] = active_next[static_cast<size_t>(u)];
        in_active[static_cast<size_t>(u)] = 0;

        if (height[static_cast<size_t>(u)] >= N || excess[static_cast<size_t>(u)] <= 0) {
            continue;
        }

        while (excess[static_cast<size_t>(u)] > 0 && height[static_cast<size_t>(u)] < N) {
            // 高度为 1 的节点可直接向虚拟汇点 T 推流
            if (height[static_cast<size_t>(u)] == 1 && sink_cap[static_cast<size_t>(u)] > 0) {
                const int64_t pushed = std::min(excess[static_cast<size_t>(u)], sink_cap[static_cast<size_t>(u)]);
                excess[static_cast<size_t>(u)] -= pushed;
                sink_cap[static_cast<size_t>(u)] -= pushed;
                if (excess[static_cast<size_t>(u)] == 0) break;
            }

            uint32_t& c = cur[static_cast<size_t>(u)];
            const uint32_t end = head[static_cast<size_t>(u) + 1];
            const int32_t target_h = height[static_cast<size_t>(u)] - 1;
            while (c < end && excess[static_cast<size_t>(u)] > 0) {
                CompactArc& e = arcs[c];
                if (e.cap > 0 && height[static_cast<size_t>(e.to)] == target_h) {
                    const int64_t pushed = std::min<int64_t>(excess[static_cast<size_t>(u)], e.cap);
                    e.cap -= static_cast<int32_t>(pushed);
                    arcs[static_cast<size_t>(e.rev)].cap += static_cast<int32_t>(pushed);
                    excess[static_cast<size_t>(u)] -= pushed;
                    const int32_t v = e.to;
                    excess[static_cast<size_t>(v)] += pushed;
                    if (!in_active[static_cast<size_t>(v)] && height[static_cast<size_t>(v)] < N) {
                        push_active(v, height[static_cast<size_t>(v)]);
                    }
                    if (e.cap == 0) {
                        ++c;
                    }
                } else {
                    ++c;
                }
            }

            if (excess[static_cast<size_t>(u)] == 0) {
                break;
            }

            // 重标号 u，并检查是否形成高度断层（Gap Relabeling）
            const int32_t old_h = height[static_cast<size_t>(u)];
            gap_remove(u, old_h);

            int32_t min_h = (sink_cap[static_cast<size_t>(u)] > 0) ? 0 : N;
            const uint32_t beg = head[static_cast<size_t>(u)];
            for (uint32_t ei = beg; ei < end; ++ei) {
                if (arcs[ei].cap > 0) {
                    const int32_t vh = height[static_cast<size_t>(arcs[ei].to)];
                    if (vh < min_h) min_h = vh;
                }
            }

            int32_t new_h = (min_h < N) ? (min_h + 1) : N;
            relabel_work += static_cast<int64_t>(end - beg) + 4;

            if (height_count[static_cast<size_t>(old_h)] == 0) {
                for (int32_t h = old_h + 1; h <= max_present_h; ++h) {
                    int32_t w = gap_head[static_cast<size_t>(h)];
                    while (w != -1) {
                        const int32_t nx = gap_next[static_cast<size_t>(w)];
                        height[static_cast<size_t>(w)] = N;
                        gap_prev[static_cast<size_t>(w)] = -1;
                        gap_next[static_cast<size_t>(w)] = -1;
                        w = nx;
                    }
                    gap_head[static_cast<size_t>(h)] = -1;
                    height_count[static_cast<size_t>(h)] = 0;
                }
                max_present_h = old_h - 1;
                new_h = N;
            }

            height[static_cast<size_t>(u)] = new_h;
            cur[static_cast<size_t>(u)] = beg;
            if (new_h < N) {
                gap_insert(u, new_h);
                if (relabel_work >= relabel_threshold) {
                    relabel_work = 0;
                    global_relabel();
                    break;
                }
            }
        }
    }

    // 最终精确割提取：从虚拟汇点 T 做一次反向残余 BFS；不可达节点即为精确源侧 S
    std::vector<uint8_t> can_reach_t(static_cast<size_t>(N), 0);
    size_t qh = 0;
    size_t qt = 0;
    for (int32_t u = 0; u < N; ++u) {
        if (sink_cap[static_cast<size_t>(u)] > 0) {
            can_reach_t[static_cast<size_t>(u)] = 1;
            bfs_q[qt++] = u;
        }
    }
    while (qh < qt) {
        const int32_t v = bfs_q[qh++];
        const uint32_t beg = head[static_cast<size_t>(v)];
        const uint32_t end = head[static_cast<size_t>(v) + 1];
        for (uint32_t ei = beg; ei < end; ++ei) {
            const CompactArc& e = arcs[ei];
            const int32_t u = e.to;
            if (!can_reach_t[static_cast<size_t>(u)] && arcs[static_cast<size_t>(e.rev)].cap > 0) {
                can_reach_t[static_cast<size_t>(u)] = 1;
                bfs_q[qt++] = u;
            }
        }
    }

    for (int32_t u = 0; u < N; ++u) {
        active_is_source[static_cast<size_t>(u)] = can_reach_t[static_cast<size_t>(u)] ? 0 : 1;
    }
}

/// 在精确收缩后的自由活跃子图上运行虚拟终端 12-byte CompactArc Dinic（零 S/T 邻接边开销）。
void SolveActiveSubgraphCompactDinic(
    int32_t n_active,
    const std::vector<uint32_t>& head,
    std::vector<CompactArc>& arcs,
    std::vector<int64_t>& excess,
    std::vector<int64_t>& sink_cap,
    std::vector<uint8_t>& active_is_source
) {
    active_is_source.assign(static_cast<size_t>(n_active), 0);
    if (n_active <= 0) {
        return;
    }

    std::vector<int32_t> source_nodes;
    source_nodes.reserve(static_cast<size_t>(n_active) / 4 + 16);
    bool any_sink = false;
    for (int32_t u = 0; u < n_active; ++u) {
        if (excess[static_cast<size_t>(u)] > 0) source_nodes.push_back(u);
        if (sink_cap[static_cast<size_t>(u)] > 0) any_sink = true;
    }
    if (source_nodes.empty()) {
        return;
    }
    if (!any_sink) {
        std::fill(active_is_source.begin(), active_is_source.end(), 1);
        return;
    }

    const int32_t N = n_active;
    std::vector<int32_t> level(static_cast<size_t>(N), -1);
    std::vector<uint32_t> cur(static_cast<size_t>(N), 0);
    std::vector<int32_t> q(static_cast<size_t>(N), 0);
    std::vector<int32_t> path_nodes;
    std::vector<uint32_t> path_edges;
    path_nodes.reserve(512);
    path_edges.reserve(512);

    int32_t sink_lvl = -1;
    auto bfs = [&]() -> bool {
        std::fill(level.begin(), level.end(), -1);
        sink_lvl = -1;
        size_t qh = 0;
        size_t qt = 0;
        for (int32_t s : source_nodes) {
            if (excess[static_cast<size_t>(s)] > 0) {
                level[static_cast<size_t>(s)] = 0;
                q[qt++] = s;
            }
        }
        while (qh < qt) {
            const int32_t u = q[qh++];
            const int32_t lu = level[static_cast<size_t>(u)];
            if (sink_lvl != -1 && lu >= sink_lvl) {
                break;
            }
            if (sink_cap[static_cast<size_t>(u)] > 0) {
                sink_lvl = lu;
                continue;
            }
            const uint32_t beg = head[static_cast<size_t>(u)];
            const uint32_t end = head[static_cast<size_t>(u) + 1];
            const int32_t next_l = lu + 1;
            for (uint32_t ei = beg; ei < end; ++ei) {
                const CompactArc& e = arcs[ei];
                if (e.cap > 0 && level[static_cast<size_t>(e.to)] == -1) {
                    level[static_cast<size_t>(e.to)] = next_l;
                    q[qt++] = e.to;
                }
            }
        }
        return sink_lvl != -1;
    };

    while (bfs()) {
        std::copy(head.begin(), head.begin() + N, cur.begin());
        for (int32_t s : source_nodes) {
            if (excess[static_cast<size_t>(s)] <= 0 || level[static_cast<size_t>(s)] != 0) {
                continue;
            }
            path_nodes.clear();
            path_edges.clear();
            path_nodes.push_back(s);

            while (!path_nodes.empty() && excess[static_cast<size_t>(s)] > 0) {
                const int32_t u = path_nodes.back();
                const int32_t lu = level[static_cast<size_t>(u)];
                if (lu == sink_lvl && sink_cap[static_cast<size_t>(u)] > 0) {
                    int64_t bottle = std::min(excess[static_cast<size_t>(s)], sink_cap[static_cast<size_t>(u)]);
                    size_t first_sat = std::numeric_limits<size_t>::max();
                    for (size_t i = 0; i < path_edges.size(); ++i) {
                        const int64_t c = static_cast<int64_t>(arcs[path_edges[i]].cap);
                        if (c < bottle) {
                            bottle = c;
                            first_sat = i;
                        }
                    }
                    excess[static_cast<size_t>(s)] -= bottle;
                    sink_cap[static_cast<size_t>(u)] -= bottle;
                    for (size_t i = 0; i < path_edges.size(); ++i) {
                        const uint32_t ei = path_edges[i];
                        arcs[ei].cap -= static_cast<int32_t>(bottle);
                        arcs[static_cast<size_t>(arcs[ei].rev)].cap += static_cast<int32_t>(bottle);
                    }
                    if (excess[static_cast<size_t>(s)] == 0) {
                        break;
                    }
                    if (first_sat != std::numeric_limits<size_t>::max()) {
                        path_nodes.resize(first_sat + 1);
                        path_edges.resize(first_sat);
                    } else if (sink_cap[static_cast<size_t>(u)] == 0) {
                        level[static_cast<size_t>(u)] = -1;
                        path_nodes.pop_back();
                        if (!path_edges.empty()) {
                            path_edges.pop_back();
                            ++cur[static_cast<size_t>(path_nodes.back())];
                        }
                    }
                    continue;
                }

                if (lu >= sink_lvl) {
                    level[static_cast<size_t>(u)] = -1;
                    path_nodes.pop_back();
                    if (!path_edges.empty()) {
                        path_edges.pop_back();
                        ++cur[static_cast<size_t>(path_nodes.back())];
                    }
                    continue;
                }

                uint32_t& c = cur[static_cast<size_t>(u)];
                const uint32_t end = head[static_cast<size_t>(u) + 1];
                const int32_t target_lvl = lu + 1;
                while (c < end) {
                    if (arcs[c].cap > 0 && level[static_cast<size_t>(arcs[c].to)] == target_lvl) {
                        break;
                    }
                    ++c;
                }
                if (c < end) {
                    path_edges.push_back(c);
                    path_nodes.push_back(arcs[c].to);
                } else {
                    level[static_cast<size_t>(u)] = -1;
                    path_nodes.pop_back();
                    if (!path_edges.empty()) {
                        path_edges.pop_back();
                        ++cur[static_cast<size_t>(path_nodes.back())];
                    }
                }
            }
        }
    }

    // 源侧残余可达 BFS：从全部剩余 excess > 0 的活跃节点出发
    size_t qh = 0;
    size_t qt = 0;
    for (int32_t s : source_nodes) {
        if (excess[static_cast<size_t>(s)] > 0 && !active_is_source[static_cast<size_t>(s)]) {
            active_is_source[static_cast<size_t>(s)] = 1;
            q[qt++] = s;
        }
    }
    while (qh < qt) {
        const int32_t u = q[qh++];
        const uint32_t beg = head[static_cast<size_t>(u)];
        const uint32_t end = head[static_cast<size_t>(u) + 1];
        for (uint32_t ei = beg; ei < end; ++ei) {
            const CompactArc& e = arcs[ei];
            if (e.cap > 0 && !active_is_source[static_cast<size_t>(e.to)]) {
                active_is_source[static_cast<size_t>(e.to)] = 1;
                q[qt++] = e.to;
            }
        }
    }
}

MinCutSolution SolveWithPersistency(const MinCutProblem& problem, bool use_compact_dinic) {
    MinCutSolution sol;
    const int32_t n = problem.node_count;
    sol.nodes_total_count = static_cast<size_t>(std::max<int32_t>(0, n));
    sol.is_source_side.assign(sol.nodes_total_count, 0);
    if (n <= 0) {
        return sol;
    }

    // 第一步：构建无向邻接 CSR，用于线性时间精确迭代强持久性图收缩（Padberg-Rinaldi / Lermé-Malgouyres）
    std::vector<uint32_t> deg(static_cast<size_t>(n), 0);
    std::vector<int64_t> inc_cap(static_cast<size_t>(n), 0);
    for (const auto& e : problem.edges) {
        if (e.capacity <= 0 || e.u == e.v) continue;
        ++deg[static_cast<size_t>(e.u)];
        ++deg[static_cast<size_t>(e.v)];
        inc_cap[static_cast<size_t>(e.u)] += e.capacity;
        inc_cap[static_cast<size_t>(e.v)] += e.capacity;
    }

    std::vector<uint32_t> adj_head(static_cast<size_t>(n) + 1, 0);
    for (int32_t i = 0; i < n; ++i) {
        adj_head[static_cast<size_t>(i) + 1] = adj_head[static_cast<size_t>(i)] + deg[static_cast<size_t>(i)];
    }
    struct NeighborCap {
        int32_t to;
        int32_t cap;
    };
    std::vector<NeighborCap> adj(adj_head[static_cast<size_t>(n)]);
    std::vector<uint32_t> fill_cur = adj_head;
    for (const auto& e : problem.edges) {
        if (e.capacity <= 0 || e.u == e.v) continue;
        adj[fill_cur[static_cast<size_t>(e.u)]++] = {e.v, e.capacity};
        adj[fill_cur[static_cast<size_t>(e.v)]++] = {e.u, e.capacity};
    }
    std::vector<uint32_t>().swap(deg);
    std::vector<uint32_t>().swap(fill_cur);

    std::vector<int64_t> w = problem.terminal_weight;
    if (static_cast<int32_t>(w.size()) < n) {
        w.resize(static_cast<size_t>(n), 0);
    }
    std::vector<int8_t> side(static_cast<size_t>(n), 0);  // +1 源侧，-1 汇侧，0 待定
    std::vector<int32_t> peel_q;
    peel_q.reserve(static_cast<size_t>(n));

    auto try_peel = [&](int32_t u) {
        if (side[static_cast<size_t>(u)] != 0) return;
        const int8_t pin = (static_cast<size_t>(u) < problem.pinned.size()) ? problem.pinned[static_cast<size_t>(u)] : 0;
        if (pin != 0) {
            side[static_cast<size_t>(u)] = pin;
            peel_q.push_back(u);
            return;
        }
        const int64_t wu = w[static_cast<size_t>(u)];
        const int64_t cu = inc_cap[static_cast<size_t>(u)];
        if (wu > 0 && wu >= cu) {
            side[static_cast<size_t>(u)] = 1;
            peel_q.push_back(u);
        } else if (wu <= 0 && -wu >= cu) {
            side[static_cast<size_t>(u)] = -1;
            peel_q.push_back(u);
        }
    };

    for (int32_t u = 0; u < n; ++u) {
        try_peel(u);
    }

    for (size_t qh = 0; qh < peel_q.size(); ++qh) {
        const int32_t u = peel_q[qh];
        const int64_t s_u = static_cast<int64_t>(side[static_cast<size_t>(u)]);
        const uint32_t beg = adj_head[static_cast<size_t>(u)];
        const uint32_t end = adj_head[static_cast<size_t>(u) + 1];
        for (uint32_t ei = beg; ei < end; ++ei) {
            const int32_t v = adj[ei].to;
            if (side[static_cast<size_t>(v)] != 0) continue;
            const int64_t cap = static_cast<int64_t>(adj[ei].cap);
            w[static_cast<size_t>(v)] += s_u * cap;
            inc_cap[static_cast<size_t>(v)] -= cap;
            try_peel(v);
        }
    }

    // 释放收缩阶段的邻接数组，降低峰值内存
    std::vector<NeighborCap>().swap(adj);
    std::vector<uint32_t>().swap(adj_head);
    std::vector<int64_t>().swap(inc_cap);
    std::vector<int32_t>().swap(peel_q);

    // 第二步：提取剩余自由活跃子图
    std::vector<int32_t> remap(static_cast<size_t>(n), -1);
    std::vector<int32_t> inv_map;
    inv_map.reserve(static_cast<size_t>(n) / 4 + 16);
    for (int32_t u = 0; u < n; ++u) {
        if (side[static_cast<size_t>(u)] == 0) {
            remap[static_cast<size_t>(u)] = static_cast<int32_t>(inv_map.size());
            inv_map.push_back(u);
        }
    }

    const int32_t n_active = static_cast<int32_t>(inv_map.size());
    sol.nodes_solved_count = static_cast<size_t>(n_active);
    sol.nodes_contracted_count = sol.nodes_total_count - sol.nodes_solved_count;

    if (n_active > 0) {
        std::vector<uint32_t> active_deg(static_cast<size_t>(n_active), 0);
        for (const auto& e : problem.edges) {
            if (e.capacity <= 0 || e.u == e.v) continue;
            const int32_t nu = remap[static_cast<size_t>(e.u)];
            const int32_t nv = remap[static_cast<size_t>(e.v)];
            if (nu >= 0 && nv >= 0) {
                ++active_deg[static_cast<size_t>(nu)];
                ++active_deg[static_cast<size_t>(nv)];
            }
        }
        std::vector<uint32_t> head(static_cast<size_t>(n_active) + 1, 0);
        for (int32_t i = 0; i < n_active; ++i) {
            head[static_cast<size_t>(i) + 1] = head[static_cast<size_t>(i)] + active_deg[static_cast<size_t>(i)];
        }
        std::vector<uint32_t> cur = head;
        std::vector<CompactArc> arcs(head[static_cast<size_t>(n_active)]);
        for (const auto& e : problem.edges) {
            if (e.capacity <= 0 || e.u == e.v) continue;
            const int32_t nu = remap[static_cast<size_t>(e.u)];
            const int32_t nv = remap[static_cast<size_t>(e.v)];
            if (nu >= 0 && nv >= 0) {
                const uint32_t iu = cur[static_cast<size_t>(nu)]++;
                const uint32_t iv = cur[static_cast<size_t>(nv)]++;
                arcs[iu] = {nv, static_cast<int32_t>(iv), e.capacity};
                arcs[iv] = {nu, static_cast<int32_t>(iu), e.capacity};
            }
        }
        std::vector<uint32_t>().swap(active_deg);
        std::vector<uint32_t>().swap(cur);

        std::vector<int64_t> excess(static_cast<size_t>(n_active), 0);
        std::vector<int64_t> sink_cap(static_cast<size_t>(n_active), 0);
        for (int32_t i = 0; i < n_active; ++i) {
            const int64_t wi = w[static_cast<size_t>(inv_map[static_cast<size_t>(i)])];
            if (wi > 0) excess[static_cast<size_t>(i)] = wi;
            else if (wi < 0) sink_cap[static_cast<size_t>(i)] = -wi;
        }

        std::vector<uint8_t> active_src;
        if (use_compact_dinic) {
            SolveActiveSubgraphCompactDinic(n_active, head, arcs, excess, sink_cap, active_src);
        } else {
            SolveActiveSubgraphHlpp(n_active, head, arcs, excess, sink_cap, active_src);
        }
        for (int32_t i = 0; i < n_active; ++i) {
            const int32_t orig_u = inv_map[static_cast<size_t>(i)];
            side[static_cast<size_t>(orig_u)] = active_src[static_cast<size_t>(i)] ? 1 : -1;
        }
    }

    for (int32_t u = 0; u < n; ++u) {
        sol.is_source_side[static_cast<size_t>(u)] = (side[static_cast<size_t>(u)] > 0) ? 1 : 0;
    }
    sol.cut_value = EvaluateCutEnergy(problem, sol.is_source_side);
    return sol;
}

MinCutSolution SolveDinicCsrBaseline(const MinCutProblem& problem) {
    MinCutSolution sol;
    const int32_t n = problem.node_count;
    sol.nodes_total_count = static_cast<size_t>(std::max<int32_t>(0, n));
    sol.nodes_contracted_count = 0;
    sol.nodes_solved_count = sol.nodes_total_count;
    sol.is_source_side.assign(sol.nodes_total_count, 0);
    if (n <= 0) {
        return sol;
    }

    const int32_t s_node = n;
    const int32_t t_node = n + 1;
    const int32_t total_n = n + 2;

    struct RawEdge {
        int32_t u;
        int32_t v;
        int64_t cap_uv;
        int64_t cap_vu;
    };
    std::vector<RawEdge> raw;
    raw.reserve(problem.edges.size() + static_cast<size_t>(n));
    std::vector<uint32_t> deg(static_cast<size_t>(total_n), 0);

    auto add_edge = [&](int32_t u, int32_t v, int64_t c_uv, int64_t c_vu) {
        if ((c_uv <= 0 && c_vu <= 0) || u == v) return;
        raw.push_back({u, v, c_uv, c_vu});
        ++deg[static_cast<size_t>(u)];
        ++deg[static_cast<size_t>(v)];
    };

    for (const auto& e : problem.edges) {
        if (e.capacity > 0 && e.u != e.v) {
            add_edge(e.u, e.v, e.capacity, e.capacity);
        }
    }
    for (int32_t u = 0; u < n; ++u) {
        const int8_t pin = (static_cast<size_t>(u) < problem.pinned.size()) ? problem.pinned[static_cast<size_t>(u)] : 0;
        if (pin > 0) {
            add_edge(s_node, u, kDinicInfCap, 0);
        } else if (pin < 0) {
            add_edge(u, t_node, kDinicInfCap, 0);
        } else {
            const int64_t wu = (static_cast<size_t>(u) < problem.terminal_weight.size()) ? problem.terminal_weight[static_cast<size_t>(u)] : 0;
            if (wu > 0) add_edge(s_node, u, wu, 0);
            else if (wu < 0) add_edge(u, t_node, -wu, 0);
        }
    }

    struct DinicEdge {
        int32_t to;
        int32_t rev;
        int64_t cap;
    };
    std::vector<uint32_t> head(static_cast<size_t>(total_n) + 1, 0);
    for (int32_t i = 0; i < total_n; ++i) {
        head[static_cast<size_t>(i) + 1] = head[static_cast<size_t>(i)] + deg[static_cast<size_t>(i)];
    }
    std::vector<uint32_t> cur = head;
    std::vector<DinicEdge> edges(head[static_cast<size_t>(total_n)]);
    for (const auto& r : raw) {
        const uint32_t iu = cur[static_cast<size_t>(r.u)]++;
        const uint32_t iv = cur[static_cast<size_t>(r.v)]++;
        edges[iu] = {r.v, static_cast<int32_t>(iv), r.cap_uv};
        edges[iv] = {r.u, static_cast<int32_t>(iu), r.cap_vu};
    }
    std::vector<RawEdge>().swap(raw);
    std::vector<uint32_t>().swap(deg);

    std::vector<int32_t> level(static_cast<size_t>(total_n), -1);
    std::vector<int32_t> q(static_cast<size_t>(total_n), 0);
    std::vector<int32_t> path_nodes;
    std::vector<uint32_t> path_edges;
    path_nodes.reserve(1024);
    path_edges.reserve(1024);

    auto bfs = [&]() -> bool {
        std::fill(level.begin(), level.end(), -1);
        level[static_cast<size_t>(s_node)] = 0;
        size_t qh = 0;
        size_t qt = 0;
        q[qt++] = s_node;
        while (qh < qt) {
            const int32_t u = q[qh++];
            const int32_t lu = level[static_cast<size_t>(u)];
            if (level[static_cast<size_t>(t_node)] != -1 && lu >= level[static_cast<size_t>(t_node)]) {
                break;
            }
            const uint32_t beg = head[static_cast<size_t>(u)];
            const uint32_t end = head[static_cast<size_t>(u) + 1];
            for (uint32_t ei = beg; ei < end; ++ei) {
                const DinicEdge& e = edges[ei];
                if (e.cap > 0 && level[static_cast<size_t>(e.to)] == -1) {
                    level[static_cast<size_t>(e.to)] = lu + 1;
                    q[qt++] = e.to;
                }
            }
        }
        return level[static_cast<size_t>(t_node)] != -1;
    };

    while (bfs()) {
        std::copy(head.begin(), head.begin() + total_n, cur.begin());
        path_nodes.clear();
        path_edges.clear();
        path_nodes.push_back(s_node);

        while (!path_nodes.empty()) {
            const int32_t u = path_nodes.back();
            if (u == t_node) {
                int64_t bottle = std::numeric_limits<int64_t>::max();
                size_t first_sat = 0;
                for (size_t i = 0; i < path_edges.size(); ++i) {
                    const int64_t c = edges[path_edges[i]].cap;
                    if (c < bottle) {
                        bottle = c;
                        first_sat = i;
                    }
                }
                for (size_t i = 0; i < path_edges.size(); ++i) {
                    const uint32_t ei = path_edges[i];
                    edges[ei].cap -= bottle;
                    edges[static_cast<size_t>(edges[ei].rev)].cap += bottle;
                }
                path_nodes.resize(first_sat + 1);
                path_edges.resize(first_sat);
                continue;
            }

            uint32_t& c = cur[static_cast<size_t>(u)];
            const uint32_t end = head[static_cast<size_t>(u) + 1];
            const int32_t target_lvl = level[static_cast<size_t>(u)] + 1;
            while (c < end) {
                if (edges[c].cap > 0 && level[static_cast<size_t>(edges[c].to)] == target_lvl) {
                    break;
                }
                ++c;
            }
            if (c < end) {
                path_edges.push_back(c);
                path_nodes.push_back(edges[c].to);
            } else {
                level[static_cast<size_t>(u)] = -1;
                path_nodes.pop_back();
                if (!path_edges.empty()) {
                    path_edges.pop_back();
                    ++cur[static_cast<size_t>(path_nodes.back())];
                }
            }
        }
    }

    // 源侧可达性 BFS
    std::vector<uint8_t> vis(static_cast<size_t>(total_n), 0);
    size_t qh = 0;
    size_t qt = 0;
    vis[static_cast<size_t>(s_node)] = 1;
    q[qt++] = s_node;
    while (qh < qt) {
        const int32_t u = q[qh++];
        const uint32_t beg = head[static_cast<size_t>(u)];
        const uint32_t end = head[static_cast<size_t>(u) + 1];
        for (uint32_t ei = beg; ei < end; ++ei) {
            if (edges[ei].cap > 0 && !vis[static_cast<size_t>(edges[ei].to)]) {
                vis[static_cast<size_t>(edges[ei].to)] = 1;
                q[qt++] = edges[ei].to;
            }
        }
    }

    for (int32_t u = 0; u < n; ++u) {
        sol.is_source_side[static_cast<size_t>(u)] = vis[static_cast<size_t>(u)];
    }
    sol.cut_value = EvaluateCutEnergy(problem, sol.is_source_side);
    return sol;
}

}  // 命名空间

int64_t EvaluateCutEnergy(
    const MinCutProblem& problem,
    const std::vector<uint8_t>& is_source_side
) {
    int64_t energy = 0;
    for (int32_t u = 0; u < problem.node_count; ++u) {
        const int8_t pin = (static_cast<size_t>(u) < problem.pinned.size()) ? problem.pinned[static_cast<size_t>(u)] : 0;
        if (pin != 0) continue;
        const int64_t wu = (static_cast<size_t>(u) < problem.terminal_weight.size()) ? problem.terminal_weight[static_cast<size_t>(u)] : 0;
        if (wu > 0 && !is_source_side[static_cast<size_t>(u)]) {
            energy += wu;
        } else if (wu < 0 && is_source_side[static_cast<size_t>(u)]) {
            energy += -wu;
        }
    }
    for (const auto& e : problem.edges) {
        if (e.capacity <= 0 || e.u == e.v) continue;
        if (is_source_side[static_cast<size_t>(e.u)] != is_source_side[static_cast<size_t>(e.v)]) {
            energy += e.capacity;
        }
    }
    return energy;
}

MinCutSolution SolveMinCut(
    const MinCutProblem& problem,
    MinCutSolverKind solver_kind
) {
    if (solver_kind == MinCutSolverKind::DinicCsr) {
        return SolveDinicCsrBaseline(problem);
    }
    if (solver_kind == MinCutSolverKind::PersistencyDinic) {
        return SolveWithPersistency(problem, true);
    }
    return SolveWithPersistency(problem, false);
}

}  // 命名空间 scw
