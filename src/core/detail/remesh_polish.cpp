/// @brief 实现特征与面组边界保持的局部翻转、半边狭长面塌缩、钝角针面分裂、切向平滑与 float32 自交回滚护栏。
#include "core/detail/remesh_polish.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <unordered_set>
#include <vector>

#include <geogram/mesh/mesh.h>
#include <geogram/mesh/mesh_AABB.h>
#include <geogram/mesh/triangle_intersection.h>
#include <verdict.h>

namespace scw {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline double FastTriMinAngleDeg(const Vec3& p0, const Vec3& p1, const Vec3& p2) {
    const Vec3 e0 = p1 - p0;
    const Vec3 e1 = p2 - p1;
    const Vec3 e2 = p0 - p2;
    const double l0 = Norm(e0);
    const double l1 = Norm(e1);
    const double l2 = Norm(e2);
    if (l0 <= 1e-18 || l1 <= 1e-18 || l2 <= 1e-18) return 0.0;
    const double c0 = std::clamp(Dot(e0, e2 * (-1.0)) / (l0 * l2), -1.0, 1.0);
    const double c1 = std::clamp(Dot(e1, e0 * (-1.0)) / (l1 * l0), -1.0, 1.0);
    const double c2 = std::clamp(Dot(e2, e1 * (-1.0)) / (l2 * l1), -1.0, 1.0);
    return std::acos(std::max({c0, c1, c2})) * (180.0 / kPi);
}

inline double FastTriMaxAngleDeg(const Vec3& p0, const Vec3& p1, const Vec3& p2) {
    const Vec3 e0 = p1 - p0;
    const Vec3 e1 = p2 - p1;
    const Vec3 e2 = p0 - p2;
    const double l0 = Norm(e0);
    const double l1 = Norm(e1);
    const double l2 = Norm(e2);
    if (l0 <= 1e-18 || l1 <= 1e-18 || l2 <= 1e-18) return 180.0;
    const double c0 = std::clamp(Dot(e0, e2 * (-1.0)) / (l0 * l2), -1.0, 1.0);
    const double c1 = std::clamp(Dot(e1, e0 * (-1.0)) / (l1 * l0), -1.0, 1.0);
    const double c2 = std::clamp(Dot(e2, e1 * (-1.0)) / (l2 * l1), -1.0, 1.0);
    return std::acos(std::min({c0, c1, c2})) * (180.0 / kPi);
}

inline double FastTriScaledJacobian(const Vec3& p0, const Vec3& p1, const Vec3& p2) {
    const Vec3 e0 = p1 - p0;
    const Vec3 e1 = p2 - p1;
    const Vec3 e2 = p0 - p2;
    const double area2 = Norm(Cross(e0, e2 * (-1.0)));
    const double denom = Norm2(e0) + Norm2(e1) + Norm2(e2);
    if (denom <= 1e-30) return 0.0;
    return (1.7320508075688772 * area2) / denom;
}

inline Vec3 TriNormalUnit(const Vec3& p0, const Vec3& p1, const Vec3& p2, double& area2) {
    const Vec3 cr = Cross(p1 - p0, p2 - p0);
    const double l = Norm(cr);
    area2 = l;
    return (l > 1e-18) ? (cr * (1.0 / l)) : Vec3{0.0, 0.0, 0.0};
}

struct FlatEdge {
    uint64_t key;
    uint32_t f0;
    uint32_t f1;
};

struct RawHalfEdge {
    uint64_t key;
    uint32_t f;
    int8_t dir;
};

std::vector<FlatEdge> BuildFlatEdges(const SurfaceMesh& m, bool* is_closed_2m = nullptr) {
    const size_t nf = m.tris.size();
    std::vector<RawHalfEdge> raw;
    raw.reserve(nf * 3);
    for (size_t fi = 0; fi < nf; ++fi) {
        const auto& t = m.tris[fi];
        for (int k = 0; k < 3; ++k) {
            const uint32_t u = t.vertices[k];
            const uint32_t v = t.vertices[(k + 1) % 3];
            raw.push_back({EdgeKey(u, v), static_cast<uint32_t>(fi), (u < v) ? int8_t(1) : int8_t(-1)});
        }
    }
    std::sort(raw.begin(), raw.end(), [](const RawHalfEdge& a, const RawHalfEdge& b) {
        if (a.key != b.key) return a.key < b.key;
        return a.f < b.f;
    });

    bool ok2m = !m.tris.empty();
    std::vector<FlatEdge> out;
    out.reserve(raw.size() / 2 + 16);
    for (size_t i = 0; i < raw.size();) {
        size_t j = i + 1;
        while (j < raw.size() && raw[j].key == raw[i].key) ++j;
        const size_t cnt = j - i;
        if (cnt == 2) {
            if (raw[i].dir + raw[i + 1].dir != 0) ok2m = false;
            out.push_back({raw[i].key, raw[i].f, raw[i + 1].f});
        } else {
            ok2m = false;
            out.push_back({raw[i].key, raw[i].f, UINT32_MAX});
        }
        i = j;
    }
    if (is_closed_2m != nullptr) *is_closed_2m = ok2m;
    return out;
}

inline bool FlatEdgeExists(const std::vector<FlatEdge>& edges, uint64_t key) {
    auto it = std::lower_bound(edges.begin(), edges.end(), key, [](const FlatEdge& e, uint64_t k) {
        return e.key < k;
    });
    return it != edges.end() && it->key == key;
}

bool VerifyClosed2ManifoldFast(const SurfaceMesh& m) {
    if (m.tris.empty()) return false;
    for (const auto& t : m.tris) {
        if (t.vertices[0] == t.vertices[1] || t.vertices[1] == t.vertices[2] || t.vertices[2] == t.vertices[0]) {
            return false;
        }
    }
    bool ok = false;
    BuildFlatEdges(m, &ok);
    return ok;
}

struct QualitySummary {
    double min_ang = 0.0;
    double mean_min_ang = 0.0;
    double mean_sj = 0.0;
    size_t sliver_below_1deg = 0;
    size_t sliver_below_5deg = 0;
};

QualitySummary MeasureMeshQuality(const SurfaceMesh& m) {
    QualitySummary q;
    if (m.tris.empty()) return q;
    q.min_ang = 180.0;
    double sum_ma = 0.0;
    double sum_sj = 0.0;
    for (const auto& t : m.tris) {
        const Vec3& p0 = m.verts[t.vertices[0]];
        const Vec3& p1 = m.verts[t.vertices[1]];
        const Vec3& p2 = m.verts[t.vertices[2]];
        double coords[3][3] = {{p0[0], p0[1], p0[2]}, {p1[0], p1[1], p1[2]}, {p2[0], p2[1], p2[2]}};
        double ma = verdict::tri_minimum_angle(3, coords);
        double sj = verdict::tri_scaled_jacobian(3, coords);
        if (!std::isfinite(ma)) ma = 0.0;
        if (!std::isfinite(sj)) sj = 0.0;
        if (ma < q.min_ang) q.min_ang = ma;
        if (ma < 1.0) ++q.sliver_below_1deg;
        if (ma < 5.0) ++q.sliver_below_5deg;
        sum_ma += ma;
        sum_sj += sj;
    }
    q.mean_min_ang = sum_ma / static_cast<double>(m.tris.size());
    q.mean_sj = sum_sj / static_cast<double>(m.tris.size());
    return q;
}

std::vector<uint32_t> FindFloat32SelfIntersections(const SurfaceMesh& m) {
    std::vector<uint32_t> bad_faces;
    if (m.tris.empty()) return bad_faces;

    GEO::Mesh geo_m;
    geo_m.vertices.create_vertices(static_cast<GEO::index_t>(m.verts.size()));
    for (size_t i = 0; i < m.verts.size(); ++i) {
        const Vec3 q = QuantizeFloat32(m.verts[i]);
        double* p = geo_m.vertices.point_ptr(static_cast<GEO::index_t>(i));
        p[0] = q[0];
        p[1] = q[1];
        p[2] = q[2];
    }
    geo_m.facets.create_triangles(static_cast<GEO::index_t>(m.tris.size()));
    for (size_t i = 0; i < m.tris.size(); ++i) {
        const GEO::index_t v0 = m.tris[i].vertices[0];
        const GEO::index_t v1 = m.tris[i].vertices[1];
        const GEO::index_t v2 = m.tris[i].vertices[2];
        geo_m.facets.set_vertex(static_cast<GEO::index_t>(i), 0, v0);
        geo_m.facets.set_vertex(static_cast<GEO::index_t>(i), 1, v1);
        geo_m.facets.set_vertex(static_cast<GEO::index_t>(i), 2, v2);
        if (v0 == v1 || v1 == v2 || v2 == v0) {
            bad_faces.push_back(static_cast<uint32_t>(i));
        } else {
            const GEO::vec3& p0 = geo_m.vertices.point(v0);
            const GEO::vec3& p1 = geo_m.vertices.point(v1);
            const GEO::vec3& p2 = geo_m.vertices.point(v2);
            if (GEO::length2(GEO::cross(p1 - p0, p2 - p0)) == 0.0) {
                bad_faces.push_back(static_cast<uint32_t>(i));
            }
        }
    }

    const double eps_box = std::max(1e-6 * m.bbox_diag, 1e-9);
    GEO::MeshFacetsAABB aabb(geo_m, GEO::AABB_INDIRECT);
    aabb.enlarge_boxes(eps_box);
    std::mutex hit_mtx;
    aabb.compute_facet_bbox_intersections(
        [&](GEO::index_t f1, GEO::index_t f2) {
            if (f1 == f2) return;
            const GEO::index_t a0 = geo_m.facets.vertex(f1, 0);
            const GEO::index_t a1 = geo_m.facets.vertex(f1, 1);
            const GEO::index_t a2 = geo_m.facets.vertex(f1, 2);
            const GEO::index_t b0 = geo_m.facets.vertex(f2, 0);
            const GEO::index_t b1 = geo_m.facets.vertex(f2, 1);
            const GEO::index_t b2 = geo_m.facets.vertex(f2, 2);
            if (MakeTriKey(a0, a1, a2) == MakeTriKey(b0, b1, b2)) {
                std::lock_guard<std::mutex> lk(hit_mtx);
                bad_faces.push_back(static_cast<uint32_t>(f1));
                bad_faces.push_back(static_cast<uint32_t>(f2));
                return;
            }
            bool hit = false;
            try {
                GEO::TriangleIsects isects;
                hit = GEO::triangles_intersections(
                    geo_m.vertices.point(a0), geo_m.vertices.point(a1), geo_m.vertices.point(a2),
                    geo_m.vertices.point(b0), geo_m.vertices.point(b1), geo_m.vertices.point(b2),
                    a0, a1, a2, b0, b1, b2, isects
                );
            } catch (...) {
                hit = true;
            }
            if (hit) {
                std::lock_guard<std::mutex> lk(hit_mtx);
                bad_faces.push_back(static_cast<uint32_t>(f1));
                bad_faces.push_back(static_cast<uint32_t>(f2));
            }
        },
        true
    );
    std::sort(bad_faces.begin(), bad_faces.end());
    bad_faces.erase(std::unique(bad_faces.begin(), bad_faces.end()), bad_faces.end());
    return bad_faces;
}

void CompactMesh(SurfaceMesh& m, const std::vector<uint8_t>& tri_alive) {
    std::vector<Triangle> ntris;
    ntris.reserve(m.tris.size());
    std::vector<uint32_t> vremap(m.verts.size(), UINT32_MAX);
    std::vector<Vec3> nverts;
    nverts.reserve(m.verts.size());
    for (size_t i = 0; i < m.tris.size(); ++i) {
        if (!tri_alive[i]) continue;
        Triangle t = m.tris[i];
        if (t.vertices[0] == t.vertices[1] || t.vertices[1] == t.vertices[2] || t.vertices[2] == t.vertices[0]) {
            continue;
        }
        for (int k = 0; k < 3; ++k) {
            const uint32_t ov = t.vertices[k];
            if (vremap[ov] == UINT32_MAX) {
                vremap[ov] = static_cast<uint32_t>(nverts.size());
                nverts.push_back(QuantizeFloat32(m.verts[ov]));
            }
            t.vertices[k] = vremap[ov];
        }
        ntris.push_back(t);
    }
    m.verts.swap(nverts);
    m.tris.swap(ntris);
    m.ComputeBounds();
}

}  // 命名空间

PolishReport PolishWatertightSurface(
    SurfaceMesh& mesh,
    bool has_patch_ids,
    const WrapOptions& options
) {
    PolishReport rep;
    const QualitySummary q_before = MeasureMeshQuality(mesh);
    rep.min_angle_before_deg = q_before.min_ang;
    rep.mean_min_angle_before_deg = q_before.mean_min_ang;
    rep.mean_scaled_jacobian_before = q_before.mean_sj;
    rep.sliver_below_1deg_before_count = q_before.sliver_below_1deg;
    rep.sliver_below_5deg_before_count = q_before.sliver_below_5deg;

    rep.min_angle_after_deg = q_before.min_ang;
    rep.mean_min_angle_after_deg = q_before.mean_min_ang;
    rep.mean_scaled_jacobian_after = q_before.mean_sj;
    rep.sliver_below_1deg_after_count = q_before.sliver_below_1deg;
    rep.sliver_below_5deg_after_count = q_before.sliver_below_5deg;

    if (!options.enable_polish || mesh.tris.size() < 4) {
        return rep;
    }

    const SurfaceMesh backup_orig = mesh;
    const double diag = std::max(mesh.bbox_diag, 1e-12);
    const double max_dev = options.polish_max_deviation_rel * diag;
    const double max_dev2 = max_dev * max_dev;
    const double cos_sharp = std::cos(options.feature_angle_deg * kPi / 180.0);
    const double cos_flip = std::cos(std::min(22.0, options.feature_angle_deg * 0.85) * kPi / 180.0);
    const double min_area2 = std::pow(1e-7 * diag, 2);

    // -------------------------------------------------------------------------
    // Phase 1: 特征与面组边界保持的局部边翻转
    // -------------------------------------------------------------------------
    const int flip_iters = std::min(2, std::max(1, options.polish_iterations));
    for (int iter = 0; iter < flip_iters; ++iter) {
        auto edges = BuildFlatEdges(mesh);
        std::vector<uint8_t> face_dirty(mesh.tris.size(), 0);
        std::unordered_set<uint64_t> created_edges;
        created_edges.reserve(edges.size() / 16 + 64);
        size_t flips_round = 0;

        for (const auto& e : edges) {
            if (e.f1 == UINT32_MAX) continue;
            const uint32_t f0 = e.f0;
            const uint32_t f1 = e.f1;
            if (face_dirty[f0] || face_dirty[f1]) continue;

            const Triangle t0 = mesh.tris[f0];
            const Triangle t1 = mesh.tris[f1];
            if (t0.patch_id != t1.patch_id) continue;

            const uint32_t u = static_cast<uint32_t>(e.key >> 32);
            const uint32_t v = static_cast<uint32_t>(e.key & 0xFFFFFFFFULL);

            int k0 = -1;
            int k1 = -1;
            for (int k = 0; k < 3; ++k) {
                if ((t0.vertices[k] == u && t0.vertices[(k + 1) % 3] == v) ||
                    (t0.vertices[k] == v && t0.vertices[(k + 1) % 3] == u)) k0 = k;
                if ((t1.vertices[k] == u && t1.vertices[(k + 1) % 3] == v) ||
                    (t1.vertices[k] == v && t1.vertices[(k + 1) % 3] == u)) k1 = k;
            }
            if (k0 < 0 || k1 < 0) continue;
            const uint32_t a = t0.vertices[k0];
            const uint32_t b = t0.vertices[(k0 + 1) % 3];
            const uint32_t w0 = t0.vertices[(k0 + 2) % 3];
            const uint32_t w1 = t1.vertices[(k1 + 2) % 3];
            if (w0 == w1 || !(t1.vertices[k1] == b && t1.vertices[(k1 + 1) % 3] == a)) continue;

            const uint64_t new_ek = EdgeKey(w0, w1);
            if (FlatEdgeExists(edges, new_ek) || created_edges.count(new_ek) > 0) continue;

            double a0 = 0.0;
            double a1 = 0.0;
            const Vec3 n0 = TriNormalUnit(mesh.verts[t0.vertices[0]], mesh.verts[t0.vertices[1]], mesh.verts[t0.vertices[2]], a0);
            const Vec3 n1 = TriNormalUnit(mesh.verts[t1.vertices[0]], mesh.verts[t1.vertices[1]], mesh.verts[t1.vertices[2]], a1);
            if (a0 <= min_area2 && a1 <= min_area2) continue;

            const double old_min_ang = std::min(
                FastTriMinAngleDeg(mesh.verts[t0.vertices[0]], mesh.verts[t0.vertices[1]], mesh.verts[t0.vertices[2]]),
                FastTriMinAngleDeg(mesh.verts[t1.vertices[0]], mesh.verts[t1.vertices[1]], mesh.verts[t1.vertices[2]])
            );
            const double old_min_sj = std::min(
                FastTriScaledJacobian(mesh.verts[t0.vertices[0]], mesh.verts[t0.vertices[1]], mesh.verts[t0.vertices[2]]),
                FastTriScaledJacobian(mesh.verts[t1.vertices[0]], mesh.verts[t1.vertices[1]], mesh.verts[t1.vertices[2]])
            );

            const double ndot = Dot(n0, n1);
            const bool is_needle_defeature = (old_min_ang < options.defeature_min_angle_deg && !has_patch_ids);
            if (ndot < cos_flip && !(is_needle_defeature && ndot > 0.75)) continue;

            double na0 = 0.0;
            double na1 = 0.0;
            const Vec3 nn0 = TriNormalUnit(mesh.verts[a], mesh.verts[w1], mesh.verts[w0], na0);
            const Vec3 nn1 = TriNormalUnit(mesh.verts[b], mesh.verts[w0], mesh.verts[w1], na1);
            if (na0 <= min_area2 || na1 <= min_area2) continue;

            Vec3 navg = n0 + n1;
            const double navg_l = Norm(navg);
            if (navg_l <= 1e-12) continue;
            navg = navg * (1.0 / navg_l);
            if (Dot(nn0, navg) < 0.78 || Dot(nn1, navg) < 0.78) continue;

            const Vec3 mid_old = (mesh.verts[a] + mesh.verts[b]) * 0.5;
            const Vec3 mid_new = (mesh.verts[w0] + mesh.verts[w1]) * 0.5;
            if (Norm2(mid_new - mid_old) > max_dev2 * 0.25) continue;

            const double new_min_ang = std::min(
                FastTriMinAngleDeg(mesh.verts[a], mesh.verts[w1], mesh.verts[w0]),
                FastTriMinAngleDeg(mesh.verts[b], mesh.verts[w0], mesh.verts[w1])
            );
            const double new_min_sj = std::min(
                FastTriScaledJacobian(mesh.verts[a], mesh.verts[w1], mesh.verts[w0]),
                FastTriScaledJacobian(mesh.verts[b], mesh.verts[w0], mesh.verts[w1])
            );

            const bool improve = (new_min_ang > old_min_ang + 2.0 && new_min_sj >= old_min_sj - 0.02) ||
                                 (old_min_ang < options.defeature_min_angle_deg && new_min_ang > old_min_ang + 0.5);
            if (!improve) continue;

            mesh.tris[f0] = {{a, w1, w0}, t0.patch_id, t0.contact_group};
            mesh.tris[f1] = {{b, w0, w1}, t1.patch_id, t1.contact_group};
            created_edges.insert(new_ek);
            face_dirty[f0] = 1;
            face_dirty[f1] = 1;
            ++flips_round;
            ++rep.edge_flip_count;
            if (is_needle_defeature) ++rep.defeature_fix_count;
        }
        if (flips_round == 0) break;
    }

    // Phase 1 独立自交审计：避免后续塌缩失败连带回滚已成功的边翻转
    if (rep.edge_flip_count > 0) {
        if (!FindFloat32SelfIntersections(mesh).empty()) {
            mesh = backup_orig;
            rep.edge_flip_count = 0;
            rep.defeature_fix_count = 0;
            ++rep.si_rollback_count;
        }
    }

    // -------------------------------------------------------------------------
    // Phase 2: 特征与 patch_id 边界锁定的半边狭长面塌缩（高质大规模网格跳过冗余全量审计）
    // -------------------------------------------------------------------------
    const bool skip_heavy_topo = (mesh.tris.size() > 150000 && q_before.mean_sj >= 0.50);
    if (!skip_heavy_topo) {
        const SurfaceMesh pre_collapse_backup = mesh;
        const size_t nv = mesh.verts.size();
        const size_t nf = mesh.tris.size();
        std::vector<uint8_t> tri_alive(nf, 1);
        std::vector<std::vector<uint32_t>> v_tris(nv);
        std::vector<uint8_t> v_locked(nv, 0);

        auto edges = BuildFlatEdges(mesh);
        std::vector<Vec3> fn(nf);
        for (size_t fi = 0; fi < nf; ++fi) {
            const auto& t = mesh.tris[fi];
            double a2 = 0.0;
            fn[fi] = TriNormalUnit(mesh.verts[t.vertices[0]], mesh.verts[t.vertices[1]], mesh.verts[t.vertices[2]], a2);
            v_tris[t.vertices[0]].push_back(static_cast<uint32_t>(fi));
            v_tris[t.vertices[1]].push_back(static_cast<uint32_t>(fi));
            v_tris[t.vertices[2]].push_back(static_cast<uint32_t>(fi));
        }

        const double short_sliver_len = has_patch_ids ? (0.002 * diag) : (0.004 * diag);
        for (const auto& e : edges) {
            if (e.f1 == UINT32_MAX) continue;
            const uint32_t u = static_cast<uint32_t>(e.key >> 32);
            const uint32_t v = static_cast<uint32_t>(e.key & 0xFFFFFFFFULL);
            const bool is_patch_bnd = (mesh.tris[e.f0].patch_id != mesh.tris[e.f1].patch_id);
            const bool is_sharp = (Dot(fn[e.f0], fn[e.f1]) < cos_sharp);
            // 始终锁定面组边界点与尖锐折边点，允许自由内点向锁定点半边塌缩
            if (is_patch_bnd || (is_sharp && (has_patch_ids || Norm(mesh.verts[u] - mesh.verts[v]) > short_sliver_len))) {
                v_locked[u] = 1;
                v_locked[v] = 1;
            }
        }

        struct CandEdge {
            double len;
            uint32_t u;
            uint32_t v;
        };
        std::vector<CandEdge> cands;
        const double ang_trigger = has_patch_ids ? 5.0 : 8.0;
        for (size_t fi = 0; fi < nf; ++fi) {
            const auto& t = mesh.tris[fi];
            if (FastTriMinAngleDeg(mesh.verts[t.vertices[0]], mesh.verts[t.vertices[1]], mesh.verts[t.vertices[2]]) >= ang_trigger) {
                continue;
            }
            for (int k = 0; k < 3; ++k) {
                uint32_t u = t.vertices[k];
                uint32_t v = t.vertices[(k + 1) % 3];
                const double l = Norm(mesh.verts[u] - mesh.verts[v]);
                if (l <= short_sliver_len && l > 0.0) {
                    if (u > v) std::swap(u, v);
                    cands.push_back({l, u, v});
                }
            }
        }
        std::sort(cands.begin(), cands.end(), [](const CandEdge& a, const CandEdge& b) {
            if (a.len != b.len) return a.len < b.len;
            if (a.u != b.u) return a.u < b.u;
            return a.v < b.v;
        });

        std::vector<uint8_t> v_touched(nv, 0);
        for (const auto& ce : cands) {
            const uint32_t u = ce.u;
            const uint32_t v = ce.v;
            if (v_touched[u] || v_touched[v]) continue;
            if (v_locked[u] && v_locked[v]) continue;

            std::vector<uint32_t> nu;
            std::vector<uint32_t> nv_list;
            std::vector<uint32_t> shared_f;
            for (uint32_t fi : v_tris[u]) {
                if (!tri_alive[fi]) continue;
                const auto& t = mesh.tris[fi];
                if (t.vertices[0] == v || t.vertices[1] == v || t.vertices[2] == v) shared_f.push_back(fi);
                for (int k = 0; k < 3; ++k) {
                    if (t.vertices[k] != u) nu.push_back(t.vertices[k]);
                }
            }
            if (shared_f.size() != 2) continue;
            if (mesh.tris[shared_f[0]].patch_id != mesh.tris[shared_f[1]].patch_id) continue;

            for (uint32_t fi : v_tris[v]) {
                if (!tri_alive[fi]) continue;
                const auto& t = mesh.tris[fi];
                for (int k = 0; k < 3; ++k) {
                    if (t.vertices[k] != v) nv_list.push_back(t.vertices[k]);
                }
            }
            std::sort(nu.begin(), nu.end());
            nu.erase(std::unique(nu.begin(), nu.end()), nu.end());
            std::sort(nv_list.begin(), nv_list.end());
            nv_list.erase(std::unique(nv_list.begin(), nv_list.end()), nv_list.end());
            if (nu.size() < 4 || nv_list.size() < 4) continue;

            // Link Condition 严格检查：公共邻点恰好为 2
            size_t common = 0;
            for (uint32_t x : nu) {
                if (std::binary_search(nv_list.begin(), nv_list.end(), x)) ++common;
            }
            if (common != 2) continue;

            const uint32_t keep = v_locked[v] ? v : u;
            const uint32_t drop = (keep == v) ? u : v;

            std::unordered_set<TriKey, TriKeyHash> keep_tris;
            for (uint32_t fi : v_tris[keep]) {
                if (!tri_alive[fi] || fi == shared_f[0] || fi == shared_f[1]) continue;
                const auto& t = mesh.tris[fi];
                keep_tris.insert(MakeTriKey(t.vertices[0], t.vertices[1], t.vertices[2]));
            }

            bool safe = true;
            double old_min = 180.0;
            double new_min = 180.0;
            for (uint32_t fi : v_tris[drop]) {
                if (!tri_alive[fi]) continue;
                const auto& t = mesh.tris[fi];
                old_min = std::min(old_min, FastTriMinAngleDeg(mesh.verts[t.vertices[0]], mesh.verts[t.vertices[1]], mesh.verts[t.vertices[2]]));
                if (fi == shared_f[0] || fi == shared_f[1]) continue;
                uint32_t nv3[3];
                Vec3 p[3];
                for (int k = 0; k < 3; ++k) {
                    nv3[k] = (t.vertices[k] == drop) ? keep : t.vertices[k];
                    p[k] = mesh.verts[nv3[k]];
                }
                if (nv3[0] == nv3[1] || nv3[1] == nv3[2] || nv3[2] == nv3[0] ||
                    keep_tris.count(MakeTriKey(nv3[0], nv3[1], nv3[2])) > 0) {
                    safe = false;
                    break;
                }
                double na2 = 0.0;
                const Vec3 nn = TriNormalUnit(p[0], p[1], p[2], na2);
                const double min_ndot = has_patch_ids ? 0.85 : 0.70;
                if (na2 <= min_area2 || Dot(nn, fn[fi]) < min_ndot) {
                    safe = false;
                    break;
                }
                new_min = std::min(new_min, FastTriMinAngleDeg(p[0], p[1], p[2]));
            }
            if (!safe || (has_patch_ids ? (new_min <= old_min + 0.25) : (new_min < old_min))) continue;

            tri_alive[shared_f[0]] = 0;
            tri_alive[shared_f[1]] = 0;
            for (uint32_t fi : v_tris[drop]) {
                if (!tri_alive[fi]) continue;
                for (int k = 0; k < 3; ++k) {
                    if (mesh.tris[fi].vertices[k] == drop) mesh.tris[fi].vertices[k] = keep;
                }
                double a2 = 0.0;
                fn[fi] = TriNormalUnit(
                    mesh.verts[mesh.tris[fi].vertices[0]],
                    mesh.verts[mesh.tris[fi].vertices[1]],
                    mesh.verts[mesh.tris[fi].vertices[2]],
                    a2
                );
                v_tris[keep].push_back(fi);
            }
            v_touched[u] = 1;
            v_touched[v] = 1;
            for (uint32_t x : nu) v_touched[x] = 1;
            for (uint32_t x : nv_list) v_touched[x] = 1;
            ++rep.edge_collapse_count;
            ++rep.defeature_fix_count;
        }

        if (rep.edge_collapse_count > 0) {
            CompactMesh(mesh, tri_alive);
            if (!VerifyClosed2ManifoldFast(mesh) || !FindFloat32SelfIntersections(mesh).empty()) {
                mesh = pre_collapse_backup;
                rep.edge_collapse_count = 0;
                ++rep.si_rollback_count;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Phase 2.5: 极端钝角狭长针面（min_ang < 2° 且 max_ang > 165°）受控长边分裂
    // -------------------------------------------------------------------------
    if (!skip_heavy_topo) {
        const SurfaceMesh pre_split_backup = mesh;
        auto edges = BuildFlatEdges(mesh);
        const size_t nf = mesh.tris.size();
        std::vector<uint8_t> face_dirty(nf, 0);
        std::vector<Vec3> fn(nf);
        for (size_t fi = 0; fi < nf; ++fi) {
            const auto& t = mesh.tris[fi];
            double a2 = 0.0;
            fn[fi] = TriNormalUnit(mesh.verts[t.vertices[0]], mesh.verts[t.vertices[1]], mesh.verts[t.vertices[2]], a2);
        }

        size_t splits_done = 0;
        const size_t max_splits = std::min<size_t>(nf / 20 + 64, 5000);
        for (const auto& e : edges) {
            if (splits_done >= max_splits) break;
            if (e.f1 == UINT32_MAX) continue;
            const uint32_t f0 = e.f0;
            const uint32_t f1 = e.f1;
            if (face_dirty[f0] || face_dirty[f1]) continue;

            const Triangle t0 = mesh.tris[f0];
            const Triangle t1 = mesh.tris[f1];
            if (t0.patch_id != t1.patch_id) continue;
            if (Dot(fn[f0], fn[f1]) < 0.96) continue;  // 仅在近共面同面组内部边上分裂

            const double ma0 = FastTriMinAngleDeg(mesh.verts[t0.vertices[0]], mesh.verts[t0.vertices[1]], mesh.verts[t0.vertices[2]]);
            const double ma1 = FastTriMinAngleDeg(mesh.verts[t1.vertices[0]], mesh.verts[t1.vertices[1]], mesh.verts[t1.vertices[2]]);
            const double xa0 = FastTriMaxAngleDeg(mesh.verts[t0.vertices[0]], mesh.verts[t0.vertices[1]], mesh.verts[t0.vertices[2]]);
            const double xa1 = FastTriMaxAngleDeg(mesh.verts[t1.vertices[0]], mesh.verts[t1.vertices[1]], mesh.verts[t1.vertices[2]]);
            const bool f0_obtuse_needle = (ma0 < 2.0 && xa0 > 165.0);
            const bool f1_obtuse_needle = (ma1 < 2.0 && xa1 > 165.0);
            if (!f0_obtuse_needle && !f1_obtuse_needle) continue;

            const uint32_t u = static_cast<uint32_t>(e.key >> 32);
            const uint32_t v = static_cast<uint32_t>(e.key & 0xFFFFFFFFULL);
            int k0 = -1;
            int k1 = -1;
            for (int k = 0; k < 3; ++k) {
                if ((t0.vertices[k] == u && t0.vertices[(k + 1) % 3] == v) ||
                    (t0.vertices[k] == v && t0.vertices[(k + 1) % 3] == u)) k0 = k;
                if ((t1.vertices[k] == u && t1.vertices[(k + 1) % 3] == v) ||
                    (t1.vertices[k] == v && t1.vertices[(k + 1) % 3] == u)) k1 = k;
            }
            if (k0 < 0 || k1 < 0) continue;
            const uint32_t a = t0.vertices[k0];
            const uint32_t b = t0.vertices[(k0 + 1) % 3];
            const uint32_t w0 = t0.vertices[(k0 + 2) % 3];
            const uint32_t w1 = t1.vertices[(k1 + 2) % 3];
            if (w0 == w1 || !(t1.vertices[k1] == b && t1.vertices[(k1 + 1) % 3] == a)) continue;

            const double len_ab = Norm(mesh.verts[b] - mesh.verts[a]);
            if (len_ab <= 1e-9 * diag) continue;
            const uint32_t apex = f0_obtuse_needle ? w0 : w1;
            const Vec3 ab = mesh.verts[b] - mesh.verts[a];
            const double t_proj = std::clamp(Dot(mesh.verts[apex] - mesh.verts[a], ab) / std::max(Norm2(ab), 1e-30), 0.2, 0.8);
            const Vec3 p_mid = QuantizeFloat32(mesh.verts[a] + ab * t_proj);

            const double old_min = std::min(ma0, ma1);
            const double n0 = FastTriMinAngleDeg(mesh.verts[a], p_mid, mesh.verts[w0]);
            const double n1 = FastTriMinAngleDeg(p_mid, mesh.verts[b], mesh.verts[w0]);
            const double n2 = FastTriMinAngleDeg(mesh.verts[b], p_mid, mesh.verts[w1]);
            const double n3 = FastTriMinAngleDeg(p_mid, mesh.verts[a], mesh.verts[w1]);
            const double new_min = std::min({n0, n1, n2, n3});
            if (new_min <= old_min + 1.0) continue;

            double a_chk = 0.0;
            if (Dot(TriNormalUnit(mesh.verts[a], p_mid, mesh.verts[w0], a_chk), fn[f0]) < 0.9 || a_chk <= min_area2) continue;
            if (Dot(TriNormalUnit(p_mid, mesh.verts[b], mesh.verts[w0], a_chk), fn[f0]) < 0.9 || a_chk <= min_area2) continue;
            if (Dot(TriNormalUnit(mesh.verts[b], p_mid, mesh.verts[w1], a_chk), fn[f1]) < 0.9 || a_chk <= min_area2) continue;
            if (Dot(TriNormalUnit(p_mid, mesh.verts[a], mesh.verts[w1], a_chk), fn[f1]) < 0.9 || a_chk <= min_area2) continue;

            const uint32_t mid_id = static_cast<uint32_t>(mesh.verts.size());
            mesh.verts.push_back(p_mid);
            mesh.tris[f0] = {{a, mid_id, w0}, t0.patch_id, t0.contact_group};
            mesh.tris[f1] = {{b, mid_id, w1}, t1.patch_id, t1.contact_group};
            mesh.tris.push_back({{mid_id, b, w0}, t0.patch_id, t0.contact_group});
            mesh.tris.push_back({{mid_id, a, w1}, t1.patch_id, t1.contact_group});
            face_dirty[f0] = 1;
            face_dirty[f1] = 1;
            ++splits_done;
            ++rep.edge_split_count;
            ++rep.defeature_fix_count;
        }
        if (splits_done > 0 && (!VerifyClosed2ManifoldFast(mesh) || !FindFloat32SelfIntersections(mesh).empty())) {
            mesh = pre_split_backup;
            rep.edge_split_count = 0;
            ++rep.si_rollback_count;
        }
    }

    // -------------------------------------------------------------------------
    // Phase 3: 特征与边界锁定的有界切向去阶梯与角度平滑
    // -------------------------------------------------------------------------
    const size_t nv = mesh.verts.size();
    const size_t nf = mesh.tris.size();
    const std::vector<Vec3> pre_smooth_verts = mesh.verts;

    std::vector<std::vector<uint32_t>> v_tris(nv);
    std::vector<std::vector<uint32_t>> v_nbrs(nv);
    std::vector<uint8_t> v_locked(nv, 0);
    std::vector<uint8_t> v_staircase(nv, 0);

    bool topo_ok = false;
    auto edges = BuildFlatEdges(mesh, &topo_ok);
    if (!topo_ok) {
        mesh = backup_orig;
        rep.edge_flip_count = 0;
        rep.edge_collapse_count = 0;
        rep.edge_split_count = 0;
        rep.defeature_fix_count = 0;
        return rep;
    }

    std::vector<Vec3> fn(nf);
    for (size_t fi = 0; fi < nf; ++fi) {
        const auto& t = mesh.tris[fi];
        double a2 = 0.0;
        fn[fi] = TriNormalUnit(mesh.verts[t.vertices[0]], mesh.verts[t.vertices[1]], mesh.verts[t.vertices[2]], a2);
        for (int k = 0; k < 3; ++k) {
            const uint32_t u = t.vertices[k];
            const uint32_t v = t.vertices[(k + 1) % 3];
            v_tris[u].push_back(static_cast<uint32_t>(fi));
            v_nbrs[u].push_back(v);
            v_nbrs[v].push_back(u);
        }
    }
    for (size_t v = 0; v < nv; ++v) {
        auto& nb = v_nbrs[v];
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    }

    std::vector<int> sharp_deg(nv, 0);
    std::vector<double> max_inc_elen(nv, 0.0);
    for (const auto& e : edges) {
        const uint32_t u = static_cast<uint32_t>(e.key >> 32);
        const uint32_t v = static_cast<uint32_t>(e.key & 0xFFFFFFFFULL);
        const double el = Norm(mesh.verts[u] - mesh.verts[v]);
        max_inc_elen[u] = std::max(max_inc_elen[u], el);
        max_inc_elen[v] = std::max(max_inc_elen[v], el);
        if (e.f1 == UINT32_MAX || mesh.tris[e.f0].patch_id != mesh.tris[e.f1].patch_id) {
            v_locked[u] = 1;
            v_locked[v] = 1;
            continue;
        }
        if (options.polish_preserve_sharp && Dot(fn[e.f0], fn[e.f1]) < cos_sharp) {
            ++sharp_deg[u];
            ++sharp_deg[v];
        }
    }

    for (size_t v = 0; v < nv; ++v) {
        if (v_locked[v]) continue;
        if (has_patch_ids) {
            if (sharp_deg[v] > 0) v_locked[v] = 1;
        } else {
            if (sharp_deg[v] >= 3 && max_inc_elen[v] < 0.01 * diag) {
                v_staircase[v] = 1;
            } else if (sharp_deg[v] > 0) {
                v_locked[v] = 1;
            }
        }
    }

    const int smooth_iters = (nf > 150000) ? std::min(2, options.polish_iterations) : options.polish_iterations;
    for (int it = 0; it < smooth_iters; ++it) {
        const double step_lambda = 0.35;
        for (size_t v = 0; v < nv; ++v) {
            if (v_locked[v] || v_nbrs[v].empty()) continue;

            Vec3 avg_n{0.0, 0.0, 0.0};
            double old_min_ang = 180.0;
            for (uint32_t fi : v_tris[v]) {
                const auto& t = mesh.tris[fi];
                double a2 = 0.0;
                const Vec3 n = TriNormalUnit(mesh.verts[t.vertices[0]], mesh.verts[t.vertices[1]], mesh.verts[t.vertices[2]], a2);
                avg_n = avg_n + n * a2;
                old_min_ang = std::min(
                    old_min_ang,
                    FastTriMinAngleDeg(mesh.verts[t.vertices[0]], mesh.verts[t.vertices[1]], mesh.verts[t.vertices[2]])
                );
            }
            const double nl = Norm(avg_n);
            if (nl <= 1e-12) continue;
            avg_n = avg_n * (1.0 / nl);

            Vec3 nbr_avg{0.0, 0.0, 0.0};
            for (uint32_t nb : v_nbrs[v]) nbr_avg = nbr_avg + mesh.verts[nb];
            nbr_avg = nbr_avg * (1.0 / static_cast<double>(v_nbrs[v].size()));

            Vec3 disp = (nbr_avg - mesh.verts[v]) * step_lambda;
            if (!v_staircase[v]) {
                disp = disp - avg_n * Dot(disp, avg_n);
            } else {
                const Vec3 n_comp = avg_n * Dot(disp, avg_n);
                disp = (disp - n_comp) + n_comp * 0.5;
            }

            const Vec3 cand = QuantizeFloat32(mesh.verts[v] + disp);
            if (Norm2(cand - pre_smooth_verts[v]) > max_dev2) continue;

            bool ok = true;
            double new_min_ang = 180.0;
            for (uint32_t fi : v_tris[v]) {
                const auto& t = mesh.tris[fi];
                const Vec3 p0 = (t.vertices[0] == v) ? cand : mesh.verts[t.vertices[0]];
                const Vec3 p1 = (t.vertices[1] == v) ? cand : mesh.verts[t.vertices[1]];
                const Vec3 p2 = (t.vertices[2] == v) ? cand : mesh.verts[t.vertices[2]];
                double na2 = 0.0;
                const Vec3 nn = TriNormalUnit(p0, p1, p2, na2);
                if (na2 <= min_area2 || Dot(nn, fn[fi]) < 0.55) {
                    ok = false;
                    break;
                }
                new_min_ang = std::min(new_min_ang, FastTriMinAngleDeg(p0, p1, p2));
            }
            if (!ok) continue;
            // 严禁平滑步骤引入新的 < 1 度极端狭长面
            if (old_min_ang >= 1.0 && new_min_ang < 1.0) continue;
            if (new_min_ang >= old_min_ang - 0.5 || (v_staircase[v] && new_min_ang >= std::min(old_min_ang, 3.0))) {
                mesh.verts[v] = cand;
                ++rep.vertex_smooth_count;
            }
        }
    }

    // 平滑后置 float32 自交回滚护栏：优先局部回滚涉交顶点，若仍残留则整步回滚
    if (rep.vertex_smooth_count > 0) {
        auto bad_faces = FindFloat32SelfIntersections(mesh);
        if (!bad_faces.empty()) {
            for (uint32_t fi : bad_faces) {
                const auto& t = mesh.tris[fi];
                for (int k = 0; k < 3; ++k) {
                    const uint32_t v = t.vertices[k];
                    mesh.verts[v] = pre_smooth_verts[v];
                    for (uint32_t nb : v_nbrs[v]) {
                        mesh.verts[nb] = pre_smooth_verts[nb];
                    }
                }
            }
            ++rep.si_rollback_count;
            if (!FindFloat32SelfIntersections(mesh).empty()) {
                mesh.verts = pre_smooth_verts;
                rep.vertex_smooth_count = 0;
                ++rep.si_rollback_count;
            }
        }
    }

    mesh.ComputeBounds();
    const QualitySummary q_after = MeasureMeshQuality(mesh);
    rep.min_angle_after_deg = q_after.min_ang;
    rep.mean_min_angle_after_deg = q_after.mean_min_ang;
    rep.mean_scaled_jacobian_after = q_after.mean_sj;
    rep.sliver_below_1deg_after_count = q_after.sliver_below_1deg;
    rep.sliver_below_5deg_after_count = q_after.sliver_below_5deg;
    return rep;
}

}  // 命名空间 scw
