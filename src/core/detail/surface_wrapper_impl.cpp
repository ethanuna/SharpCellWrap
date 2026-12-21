/// @brief 实现 SharpCellWrap V1.1 核心构造式水密表面包裹管线（Stage 0 至 Stage 6）。
#include "scw/core/surface_wrapper.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <queue>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <Eigen/Core>
#include <geogram/basic/attributes.h>
#include <geogram/basic/command_line.h>
#include <geogram/basic/command_line_args.h>
#include <geogram/basic/common.h>
#include <geogram/basic/geometry.h>
#include <geogram/basic/geometry_nd.h>
#include <geogram/basic/logger.h>
#include <geogram/basic/numeric.h>
#include <geogram/basic/process.h>
#include <geogram/delaunay/delaunay.h>
#include <geogram/mesh/mesh.h>
#include <geogram/mesh/mesh_AABB.h>
#include <geogram/mesh/mesh_surface_intersection.h>
#include <geogram/mesh/triangle_intersection.h>
#include <geogram/numerics/predicates.h>
#include <igl/Hit.h>
#include <igl/embree/EmbreeIntersector.h>
#include <igl/fast_winding_number.h>
#include <igl/winding_number_antipodal.h>

#include "core/detail/mincut_solver.h"
#include "core/detail/remesh_polish.h"

namespace scw {

namespace detail {

namespace {

constexpr double kPi = 3.14159265358979323846;

std::once_flag g_geo_init_flag;
// 保护 Geogram 顶层 Delaunay 构造的并发安全（规避 Geogram #307/#413）
std::mutex g_delaunay_mutex;

struct GridKey {
    int64_t x = 0;
    int64_t y = 0;
    int64_t z = 0;
    bool operator==(const GridKey& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct GridKeyHash {
    size_t operator()(const GridKey& k) const {
        const uint64_t h = (static_cast<uint64_t>(k.x) * 73856093ULL) ^
                           (static_cast<uint64_t>(k.y) * 19349663ULL) ^
                           (static_cast<uint64_t>(k.z) * 83492791ULL);
        return static_cast<size_t>(h ^ (h >> 33));
    }
};

struct Float32Key {
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t z = 0;
    bool operator==(const Float32Key& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct Float32KeyHash {
    size_t operator()(const Float32Key& k) const {
        uint64_t h = static_cast<uint64_t>(k.x) * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<uint64_t>(k.y) * 0xBF58476D1CE4E5B9ULL + (h << 6) + (h >> 2);
        h ^= static_cast<uint64_t>(k.z) * 0x94D049BB133111EBULL + (h << 6) + (h >> 2);
        return static_cast<size_t>(h);
    }
};

Float32Key MakeFloat32Key(const Vec3& p) {
    auto bits = [](double v) -> uint32_t {
        float f = static_cast<float>(v);
        if (f == 0.0f) f = 0.0f;
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(uint32_t));
        return u;
    };
    return {bits(p[0]), bits(p[1]), bits(p[2])};
}

class TrackedIntersection : public GEO::MeshSurfaceIntersection {
public:
    explicit TrackedIntersection(GEO::Mesh& m) : GEO::MeshSurfaceIntersection(m) {}

    void PropagateInt32Attr(const std::string& attr_name, int32_t default_val) {
        GEO::Attribute<int32_t> src_attr;
        src_attr.bind_if_is_defined(readonly_mesh().facets.attributes(), attr_name);
        if (!src_attr.is_bound()) return;
        GEO::Attribute<int32_t> dst_attr(target_mesh().facets.attributes(), attr_name);
        for (GEO::index_t f : target_mesh().facets) {
            const GEO::index_t orig = get_initial_facet(f);
            dst_attr[f] = (orig < readonly_mesh().facets.nb()) ? src_attr[orig] : default_val;
        }
    }
};

std::vector<Vec3> FibonacciSphereDirs(int count) {
    std::vector<Vec3> dirs;
    dirs.reserve(static_cast<size_t>(count));
    const double ga = kPi * (3.0 - std::sqrt(5.0));
    for (int i = 0; i < count; ++i) {
        const double y = 1.0 - (2.0 * (i + 0.5)) / count;
        const double r = std::sqrt(std::max(0.0, 1.0 - y * y));
        const double theta = ga * i;
        dirs.push_back({std::cos(theta) * r, y, std::sin(theta) * r});
    }
    return dirs;
}

void BuildEigenMesh(const SurfaceMesh& s, Eigen::MatrixXd& vd, Eigen::MatrixXf& vf, Eigen::MatrixXi& f_mat) {
    vd.resize(static_cast<Eigen::Index>(s.verts.size()), 3);
    vf.resize(static_cast<Eigen::Index>(s.verts.size()), 3);
    for (size_t i = 0; i < s.verts.size(); ++i) {
        vd(i, 0) = s.verts[i][0];
        vd(i, 1) = s.verts[i][1];
        vd(i, 2) = s.verts[i][2];
        vf(i, 0) = static_cast<float>(s.verts[i][0]);
        vf(i, 1) = static_cast<float>(s.verts[i][1]);
        vf(i, 2) = static_cast<float>(s.verts[i][2]);
    }
    f_mat.resize(static_cast<Eigen::Index>(s.tris.size()), 3);
    for (size_t i = 0; i < s.tris.size(); ++i) {
        f_mat(i, 0) = static_cast<int>(s.tris[i].vertices[0]);
        f_mat(i, 1) = static_cast<int>(s.tris[i].vertices[1]);
        f_mat(i, 2) = static_cast<int>(s.tris[i].vertices[2]);
    }
}

struct NormTransform {
    bool active = false;
    bool snap_world_f32 = true;
    Vec3 origin = {0.0, 0.0, 0.0};
    double scale = 1.0;
    double inv_scale = 1.0;

    static NormTransform FromMesh(const SurfaceMesh& raw, bool enable) {
        NormTransform tf;
        if (!enable || raw.verts.empty()) return tf;
        tf.active = true;
        tf.origin = (raw.bbox_min + raw.bbox_max) * 0.5;
        tf.scale = std::max(raw.bbox_diag * 0.5, 1e-12);
        tf.inv_scale = 1.0 / tf.scale;
        double max_abs = 0.0;
        for (int c = 0; c < 3; ++c) {
            max_abs = std::max({max_abs, std::abs(raw.bbox_min[c]), std::abs(raw.bbox_max[c])});
        }
        // 大坐标偏移场景下避免阶段 1-2 过早世界坐标 float32 舍入破坏几何拓扑
        const double world_ulp = std::max(max_abs, tf.scale) * 1.1920929e-7;
        tf.snap_world_f32 = (world_ulp < 1e-4 * tf.scale);
        return tf;
    }

    Vec3 ToNorm(const Vec3& pw) const {
        if (!active) return pw;
        return (pw - origin) * inv_scale;
    }

    Vec3 ToWorld(const Vec3& pn) const {
        if (!active) return pn;
        return pn * scale + origin;
    }

    Vec3 SnapNorm(const Vec3& pn) const {
        if (!active) return QuantizeFloat32(pn);
        if (snap_world_f32) {
            const Vec3 pw = QuantizeFloat32(pn * scale + origin);
            return (pw - origin) * inv_scale;
        }
        return QuantizeFloat32(pn);
    }
};

SurfaceMesh SanitizeAndDedup(const SurfaceMesh& raw, const NormTransform& tf, double weld_rel) {
    SurfaceMesh out;
    if (raw.verts.empty() || raw.tris.empty()) return out;

    const double tol = std::max(weld_rel * raw.bbox_diag, 1e-12);
    const double inv_tol = 1.0 / tol;
    const double tol2 = tol * tol;

    std::unordered_map<GridKey, std::vector<uint32_t>, GridKeyHash> grid;
    grid.reserve(raw.verts.size() / 2 + 16);
    std::vector<uint32_t> vmap(raw.verts.size(), 0);
    out.verts.reserve(raw.verts.size() / 3 + 16);

    for (size_t i = 0; i < raw.verts.size(); ++i) {
        const Vec3& p = raw.verts[i];
        const int64_t gx = static_cast<int64_t>(std::floor((p[0] - raw.bbox_min[0]) * inv_tol));
        const int64_t gy = static_cast<int64_t>(std::floor((p[1] - raw.bbox_min[1]) * inv_tol));
        const int64_t gz = static_cast<int64_t>(std::floor((p[2] - raw.bbox_min[2]) * inv_tol));

        uint32_t found = UINT32_MAX;
        double best_d2 = tol2;
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    auto it = grid.find({gx + dx, gy + dy, gz + dz});
                    if (it == grid.end()) continue;
                    for (uint32_t cand : it->second) {
                        const double d2 = Norm2(p - out.verts[cand]);
                        if (d2 <= best_d2) {
                            best_d2 = d2;
                            found = cand;
                        }
                    }
                }
            }
        }
        if (found == UINT32_MAX) {
            found = static_cast<uint32_t>(out.verts.size());
            out.verts.push_back(tf.SnapNorm(p));
            grid[{gx, gy, gz}].push_back(found);
        }
        vmap[i] = found;
    }

    const double min_area2 = std::pow(1e-7 * raw.bbox_diag, 4);
    std::unordered_map<TriKey, size_t, TriKeyHash> tri_seen;
    tri_seen.reserve(raw.tris.size());
    out.tris.reserve(raw.tris.size());

    for (const auto& t : raw.tris) {
        const uint32_t a = vmap[t.vertices[0]];
        const uint32_t b = vmap[t.vertices[1]];
        const uint32_t c = vmap[t.vertices[2]];
        if (a == b || b == c || c == a) continue;
        const Vec3 cr = Cross(out.verts[b] - out.verts[a], out.verts[c] - out.verts[a]);
        if (Norm2(cr) <= 4.0 * min_area2) continue;
        const TriKey tk = MakeTriKey(a, b, c);
        auto it = tri_seen.find(tk);
        if (it == tri_seen.end()) {
            tri_seen[tk] = out.tris.size();
            out.tris.push_back({{a, b, c}, t.patch_id, t.contact_group});
        } else if (out.tris[it->second].patch_id < 0 && t.patch_id >= 0) {
            out.tris[it->second].patch_id = t.patch_id;
        }
    }
    out.ComputeBounds();
    return out;
}

struct OrientStats {
    size_t components = 0;
    size_t flipped_faces_mst = 0;
    size_t flipped_components_vis = 0;
    size_t pruned_baffle_tris = 0;
};

OrientStats ReorientAndPruneStraySheets(SurfaceMesh& soup, bool enable_baffle_pruning) {
    OrientStats st;
    const size_t nf = soup.tris.size();
    if (nf == 0) return st;

    struct IncFace {
        uint32_t f;
        int8_t dir;
    };
    std::unordered_map<uint64_t, std::vector<IncFace>> edge_faces;
    edge_faces.reserve(nf * 2);

    std::vector<Vec3> fn(nf);
    std::vector<double> farea(nf);
    for (size_t fi = 0; fi < nf; ++fi) {
        const auto& t = soup.tris[fi];
        const Vec3 cr = Cross(soup.verts[t.vertices[1]] - soup.verts[t.vertices[0]],
                              soup.verts[t.vertices[2]] - soup.verts[t.vertices[0]]);
        const double len = Norm(cr);
        farea[fi] = 0.5 * len;
        fn[fi] = (len > 1e-18) ? (cr * (1.0 / len)) : Vec3{0.0, 0.0, 1.0};
        for (int k = 0; k < 3; ++k) {
            const uint32_t u = t.vertices[k];
            const uint32_t v = t.vertices[(k + 1) % 3];
            const int8_t d = (u < v) ? 1 : -1;
            edge_faces[EdgeKey(u, v)].push_back({static_cast<uint32_t>(fi), d});
        }
    }

    struct DualEdge {
        uint32_t to;
        bool same_dir;
        double weight;
    };
    std::vector<std::vector<DualEdge>> dual(nf);
    for (const auto& kv : edge_faces) {
        if (kv.second.size() != 2) continue;
        const uint32_t f0 = kv.second[0].f;
        const uint32_t f1 = kv.second[1].f;
        if (f0 == f1) continue;
        const bool same_dir = (kv.second[0].dir == kv.second[1].dir);
        const uint32_t u = static_cast<uint32_t>(kv.first >> 32);
        const uint32_t v = static_cast<uint32_t>(kv.first & 0xFFFFFFFFULL);
        const double elen = Norm(soup.verts[v] - soup.verts[u]);
        const double cos_ang = std::abs(Dot(fn[f0], fn[f1]));
        const double w = elen * (0.2 + cos_ang);
        dual[f0].push_back({f1, same_dir, w});
        dual[f1].push_back({f0, same_dir, w});
    }
    for (auto& dl : dual) {
        std::sort(dl.begin(), dl.end(), [](const DualEdge& a, const DualEdge& b) { return a.to < b.to; });
    }

    std::vector<int32_t> comp_id(nf, -1);
    std::vector<uint8_t> flip(nf, 0);
    std::vector<std::vector<uint32_t>> comps;

    struct PqItem {
        double w;
        uint32_t f;
        uint8_t target_flip;
    };
    struct PqCmp {
        bool operator()(const PqItem& a, const PqItem& b) const {
            if (a.w != b.w) return a.w < b.w;
            return a.f > b.f;
        }
    };

    for (size_t seed = 0; seed < nf; ++seed) {
        if (comp_id[seed] != -1) continue;
        const int32_t cid = static_cast<int32_t>(comps.size());
        comps.emplace_back();
        std::priority_queue<PqItem, std::vector<PqItem>, PqCmp> pq;
        pq.push({1.0, static_cast<uint32_t>(seed), 0});
        while (!pq.empty()) {
            const auto cur = pq.top();
            pq.pop();
            if (comp_id[cur.f] != -1) continue;
            comp_id[cur.f] = cid;
            flip[cur.f] = cur.target_flip;
            comps.back().push_back(cur.f);
            for (const auto& e : dual[cur.f]) {
                if (comp_id[e.to] != -1) continue;
                const uint8_t nf_flip = cur.target_flip ^ (e.same_dir ? 1 : 0);
                pq.push({e.weight, e.to, nf_flip});
            }
        }
    }
    st.components = comps.size();

    for (size_t fi = 0; fi < nf; ++fi) {
        if (flip[fi]) {
            std::swap(soup.tris[fi].vertices[1], soup.tris[fi].vertices[2]);
            fn[fi] = fn[fi] * (-1.0);
            ++st.flipped_faces_mst;
        }
    }

    Eigen::MatrixXd vd;
    Eigen::MatrixXf vf;
    Eigen::MatrixXi f_mat;
    BuildEigenMesh(soup, vd, vf, f_mat);
    igl::embree::EmbreeIntersector ei;
    ei.init(vf, f_mat);

    const auto hemi_dirs = FibonacciSphereDirs(20);
    const float eps = static_cast<float>(std::max(1e-4 * soup.bbox_diag, 1e-6));
    std::vector<uint8_t> drop_face(nf, 0);

    for (const auto& comp : comps) {
        if (comp.empty()) continue;
        const size_t step = std::max<size_t>(1, comp.size() / 160);
        double vis_plus = 0.0;
        double vis_minus = 0.0;
        double signed_vol = 0.0;
        size_t comp_bnd_edges = 0;
        bool is_planar = true;
        const Vec3 ref_n = fn[comp[0]];

        for (uint32_t fi : comp) {
            const auto& t = soup.tris[fi];
            signed_vol += Dot(soup.verts[t.vertices[0]],
                              Cross(soup.verts[t.vertices[1]], soup.verts[t.vertices[2]])) / 6.0;
            if (std::abs(Dot(fn[fi], ref_n)) < 0.995) is_planar = false;
            for (int k = 0; k < 3; ++k) {
                auto it = edge_faces.find(EdgeKey(t.vertices[k], t.vertices[(k + 1) % 3]));
                if (it != edge_faces.end() && it->second.size() == 1) ++comp_bnd_edges;
            }
        }
        for (size_t idx = 0; idx < comp.size(); idx += step) {
            const uint32_t fi = comp[idx];
            const auto& t = soup.tris[fi];
            const Vec3 c = (soup.verts[t.vertices[0]] + soup.verts[t.vertices[1]] + soup.verts[t.vertices[2]]) * (1.0 / 3.0);
            const Vec3& n = fn[fi];
            const double w = std::max(farea[fi], 1e-12);
            const Eigen::RowVector3f orig_p(
                static_cast<float>(c[0] + eps * n[0]),
                static_cast<float>(c[1] + eps * n[1]),
                static_cast<float>(c[2] + eps * n[2])
            );
            const Eigen::RowVector3f orig_m(
                static_cast<float>(c[0] - eps * n[0]),
                static_cast<float>(c[1] - eps * n[1]),
                static_cast<float>(c[2] - eps * n[2])
            );
            for (const auto& d : hemi_dirs) {
                const double dn = Dot(d, n);
                igl::Hit<float> hit;
                if (dn > 0.15) {
                    const Eigen::RowVector3f df(static_cast<float>(d[0]), static_cast<float>(d[1]), static_cast<float>(d[2]));
                    if (!ei.intersectRay(orig_p, df, hit)) vis_plus += w;
                } else if (dn < -0.15) {
                    const Eigen::RowVector3f df(static_cast<float>(d[0]), static_cast<float>(d[1]), static_cast<float>(d[2]));
                    if (!ei.intersectRay(orig_m, df, hit)) vis_minus += w;
                }
            }
        }

        const double vmax = std::max(vis_plus, vis_minus);
        const double vmin = std::min(vis_plus, vis_minus);
        const bool both_sides_symmetric = (vmax <= 1e-12) || (vmin >= 0.12 * vmax);
        if (enable_baffle_pruning && comp_bnd_edges > 0 && is_planar && comp.size() <= 16 &&
            comp.size() * 4 < nf && both_sides_symmetric) {
            for (uint32_t fi : comp) {
                drop_face[fi] = 1;
                ++st.pruned_baffle_tris;
            }
            continue;
        }

        bool do_flip = false;
        if (vis_plus + vis_minus > 1e-12) {
            do_flip = (vis_minus > vis_plus * 1.02);
        } else if (signed_vol < 0.0) {
            do_flip = true;
        }
        if (do_flip) {
            ++st.flipped_components_vis;
            for (uint32_t fi : comp) {
                std::swap(soup.tris[fi].vertices[1], soup.tris[fi].vertices[2]);
            }
        }
    }

    if (st.pruned_baffle_tris > 0) {
        std::vector<Triangle> kept;
        kept.reserve(nf - st.pruned_baffle_tris);
        for (size_t fi = 0; fi < nf; ++fi) {
            if (!drop_face[fi]) kept.push_back(soup.tris[fi]);
        }
        std::vector<uint32_t> remap(soup.verts.size(), UINT32_MAX);
        std::vector<Vec3> nverts;
        nverts.reserve(soup.verts.size());
        for (auto& t : kept) {
            for (int k = 0; k < 3; ++k) {
                const uint32_t ov = t.vertices[k];
                if (remap[ov] == UINT32_MAX) {
                    remap[ov] = static_cast<uint32_t>(nverts.size());
                    nverts.push_back(soup.verts[ov]);
                }
                t.vertices[k] = remap[ov];
            }
        }
        soup.verts.swap(nverts);
        soup.tris.swap(kept);
        soup.ComputeBounds();
    }
    return st;
}

SurfaceMesh ExactCorefineGeogram(const SurfaceMesh& clean, const NormTransform& tf) {
    GEO::Mesh geo_m;
    geo_m.vertices.create_vertices(static_cast<GEO::index_t>(clean.verts.size()));
    for (size_t i = 0; i < clean.verts.size(); ++i) {
        double* p = geo_m.vertices.point_ptr(static_cast<GEO::index_t>(i));
        p[0] = clean.verts[i][0];
        p[1] = clean.verts[i][1];
        p[2] = clean.verts[i][2];
    }
    geo_m.facets.create_triangles(static_cast<GEO::index_t>(clean.tris.size()));
    GEO::Attribute<int32_t> pid(geo_m.facets.attributes(), "patch_id");
    GEO::Attribute<int32_t> grp(geo_m.facets.attributes(), "contact_group");
    for (size_t i = 0; i < clean.tris.size(); ++i) {
        const GEO::index_t fi = static_cast<GEO::index_t>(i);
        geo_m.facets.set_vertex(fi, 0, clean.tris[i].vertices[0]);
        geo_m.facets.set_vertex(fi, 1, clean.tris[i].vertices[1]);
        geo_m.facets.set_vertex(fi, 2, clean.tris[i].vertices[2]);
        pid[fi] = clean.tris[i].patch_id;
        grp[fi] = clean.tris[i].contact_group;
    }

    TrackedIntersection isect(geo_m);
    isect.set_radial_sort(false);
    isect.set_verbose(false);
    isect.intersect();
    isect.PropagateInt32Attr("patch_id", -1);
    isect.PropagateInt32Attr("contact_group", 0);

    SurfaceMesh out;
    std::unordered_map<Float32Key, uint32_t, Float32KeyHash> vhash;
    vhash.reserve(geo_m.vertices.nb());
    std::vector<uint32_t> vmap(geo_m.vertices.nb(), 0);
    out.verts.reserve(geo_m.vertices.nb());

    for (GEO::index_t v : geo_m.vertices) {
        const double* p = geo_m.vertices.point_ptr(v);
        const Vec3 q = tf.SnapNorm({p[0], p[1], p[2]});
        const Float32Key k = MakeFloat32Key(q);
        auto it = vhash.find(k);
        if (it == vhash.end()) {
            const uint32_t id = static_cast<uint32_t>(out.verts.size());
            vhash[k] = id;
            out.verts.push_back(q);
            vmap[v] = id;
        } else {
            vmap[v] = it->second;
        }
    }

    const double min_area2 = std::pow(1e-7 * clean.bbox_diag, 4);
    std::unordered_map<TriKey, size_t, TriKeyHash> tseen;
    tseen.reserve(geo_m.facets.nb());
    out.tris.reserve(geo_m.facets.nb());
    for (GEO::index_t f : geo_m.facets) {
        if (geo_m.facets.nb_vertices(f) != 3) continue;
        const uint32_t a = vmap[geo_m.facets.vertex(f, 0)];
        const uint32_t b = vmap[geo_m.facets.vertex(f, 1)];
        const uint32_t c = vmap[geo_m.facets.vertex(f, 2)];
        if (a == b || b == c || c == a) continue;
        const Vec3 cr = Cross(out.verts[b] - out.verts[a], out.verts[c] - out.verts[a]);
        if (Norm2(cr) <= 4.0 * min_area2) continue;
        const TriKey tk = MakeTriKey(a, b, c);
        const int32_t fpid = pid[f];
        const int32_t fgrp = grp[f];
        auto it = tseen.find(tk);
        if (it == tseen.end()) {
            tseen[tk] = out.tris.size();
            out.tris.push_back({{a, b, c}, fpid, fgrp});
        } else if (out.tris[it->second].patch_id < 0 && fpid >= 0) {
            out.tris[it->second].patch_id = fpid;
        }
    }
    out.ComputeBounds();
    return out;
}

struct TetStarIndex {
    std::vector<uint32_t> v_off;
    std::vector<uint32_t> v_tets;
    std::vector<double> t_vol;

    void Build(const GEO::Delaunay* del, const std::vector<Vec3>& verts, bool compute_vol) {
        const GEO::index_t nt = del->nb_cells();
        const size_t nv = verts.size();
        v_off.assign(nv + 1, 0);
        if (compute_vol) t_vol.resize(nt);
        else t_vol.clear();
        for (GEO::index_t t = 0; t < nt; ++t) {
            const uint32_t v0 = del->cell_vertex(t, 0);
            const uint32_t v1 = del->cell_vertex(t, 1);
            const uint32_t v2 = del->cell_vertex(t, 2);
            const uint32_t v3 = del->cell_vertex(t, 3);
            ++v_off[v0 + 1];
            ++v_off[v1 + 1];
            ++v_off[v2 + 1];
            ++v_off[v3 + 1];
            if (compute_vol) {
                t_vol[t] = std::abs(Dot(verts[v1] - verts[v0], Cross(verts[v2] - verts[v0], verts[v3] - verts[v0]))) / 6.0;
            }
        }
        for (size_t i = 0; i < nv; ++i) v_off[i + 1] += v_off[i];
        v_tets.resize(v_off[nv]);
        std::vector<uint32_t> cur = v_off;
        for (GEO::index_t t = 0; t < nt; ++t) {
            for (GEO::index_t k = 0; k < 4; ++k) {
                const uint32_t v = del->cell_vertex(t, k);
                v_tets[cur[v]++] = static_cast<uint32_t>(t);
            }
        }
    }

    inline bool HasEdge(const GEO::Delaunay* del, uint32_t u, uint32_t v) const {
        const uint32_t du = v_off[u + 1] - v_off[u];
        const uint32_t dv = v_off[v + 1] - v_off[v];
        const uint32_t sv = (du <= dv) ? u : v;
        const uint32_t ov = (sv == u) ? v : u;
        for (uint32_t idx = v_off[sv]; idx < v_off[sv + 1]; ++idx) {
            const uint32_t t = v_tets[idx];
            if (del->cell_vertex(t, 0) == ov || del->cell_vertex(t, 1) == ov ||
                del->cell_vertex(t, 2) == ov || del->cell_vertex(t, 3) == ov) {
                return true;
            }
        }
        return false;
    }

    inline bool HasFace(const GEO::Delaunay* del, uint32_t a, uint32_t b, uint32_t c) const {
        const uint32_t da = v_off[a + 1] - v_off[a];
        const uint32_t db = v_off[b + 1] - v_off[b];
        const uint32_t dc = v_off[c + 1] - v_off[c];
        uint32_t sv = a;
        uint32_t o1 = b;
        uint32_t o2 = c;
        if (db < da && db <= dc) { sv = b; o1 = a; o2 = c; }
        else if (dc < da && dc < db) { sv = c; o1 = a; o2 = b; }
        for (uint32_t idx = v_off[sv]; idx < v_off[sv + 1]; ++idx) {
            const uint32_t t = v_tets[idx];
            const uint32_t v0 = del->cell_vertex(t, 0);
            const uint32_t v1 = del->cell_vertex(t, 1);
            const uint32_t v2 = del->cell_vertex(t, 2);
            const uint32_t v3 = del->cell_vertex(t, 3);
            const bool h1 = (v0 == o1 || v1 == o1 || v2 == o1 || v3 == o1);
            if (!h1) continue;
            if (v0 == o2 || v1 == o2 || v2 == o2 || v3 == o2) return true;
        }
        return false;
    }
};

struct DelaunayStageResult {
    GEO::Delaunay_var del;
    std::vector<Vec3> verts;
    std::vector<uint8_t> is_cage;
    std::unordered_map<TriKey, int32_t, TriKeyHash> input_face_map;
    std::vector<Triangle> refined_tris;
    size_t steiner_added = 0;
    int rounds = 0;
    double sharp_edge_recovery_ratio = 1.0;
    double face_recovery_ratio = 1.0;
};

DelaunayStageResult BuildConformingDelaunay(SurfaceMesh soup, const NormTransform& tf, const WrapOptions& opt) {
    DelaunayStageResult res;
    res.verts = soup.verts;
    const double diag = soup.bbox_diag;

    std::unordered_map<uint64_t, std::vector<uint32_t>> e2f;
    e2f.reserve(soup.tris.size() * 2);
    std::vector<Vec3> fnorm(soup.tris.size());
    for (size_t fi = 0; fi < soup.tris.size(); ++fi) {
        const auto& t = soup.tris[fi];
        const Vec3 cr = Cross(res.verts[t.vertices[1]] - res.verts[t.vertices[0]],
                              res.verts[t.vertices[2]] - res.verts[t.vertices[0]]);
        const double l = Norm(cr);
        fnorm[fi] = (l > 1e-18) ? (cr * (1.0 / l)) : Vec3{0.0, 0.0, 1.0};
        for (int k = 0; k < 3; ++k) {
            e2f[EdgeKey(t.vertices[k], t.vertices[(k + 1) % 3])].push_back(static_cast<uint32_t>(fi));
        }
    }

    const double cos_sharp = std::cos(opt.feature_angle_deg * kPi / 180.0);
    const double cos_curved = std::cos(opt.curved_angle_deg * kPi / 180.0);

    std::vector<uint64_t> feat_edges;
    std::vector<uint64_t> curved_edges;
    feat_edges.reserve(e2f.size() / 4 + 16);
    curved_edges.reserve(e2f.size() / 2 + 16);
    for (const auto& kv : e2f) {
        const auto& fl = kv.second;
        if (fl.size() != 2) {
            feat_edges.push_back(kv.first);
        } else {
            const double dp = std::abs(Dot(fnorm[fl[0]], fnorm[fl[1]]));
            if (dp < cos_sharp) feat_edges.push_back(kv.first);
            else if (dp < cos_curved) curved_edges.push_back(kv.first);
        }
    }
    std::sort(feat_edges.begin(), feat_edges.end());
    std::sort(curved_edges.begin(), curved_edges.end());

    std::unordered_map<Float32Key, uint32_t, Float32KeyHash> vhash;
    vhash.reserve(res.verts.size() * 2 + 64);
    for (size_t i = 0; i < res.verts.size(); ++i) {
        vhash[MakeFloat32Key(res.verts[i])] = static_cast<uint32_t>(i);
    }

    // 外部 26 点封闭笼
    res.is_cage.assign(res.verts.size(), 0);
    const double pad = std::max(0.15, opt.cage_margin_rel) * diag;
    const Vec3 clo = soup.bbox_min - Vec3{pad, pad, pad};
    const Vec3 chi = soup.bbox_max + Vec3{pad, pad, pad};
    const Vec3 cmid = (clo + chi) * 0.5;
    const double xs[3] = {clo[0], cmid[0], chi[0]};
    const double ys[3] = {clo[1], cmid[1], chi[1]};
    const double zs[3] = {clo[2], cmid[2], chi[2]};
    for (int ix = 0; ix < 3; ++ix) {
        for (int iy = 0; iy < 3; ++iy) {
            for (int iz = 0; iz < 3; ++iz) {
                if (ix == 1 && iy == 1 && iz == 1) continue;
                const Vec3 p = tf.SnapNorm({xs[ix], ys[iy], zs[iz]});
                const Float32Key fk = MakeFloat32Key(p);
                if (vhash.find(fk) == vhash.end()) {
                    const uint32_t id = static_cast<uint32_t>(res.verts.size());
                    vhash[fk] = id;
                    res.verts.push_back(p);
                    res.is_cage.push_back(1);
                }
            }
        }
    }

    auto add_point = [&](const Vec3& raw_p) -> uint32_t {
        const Vec3 q = tf.SnapNorm(raw_p);
        const Float32Key fk = MakeFloat32Key(q);
        auto it = vhash.find(fk);
        if (it != vhash.end()) return it->second;
        const uint32_t id = static_cast<uint32_t>(res.verts.size());
        vhash[fk] = id;
        res.verts.push_back(q);
        res.is_cage.push_back(0);
        ++res.steiner_added;
        return id;
    };

    const double min_split_len = std::max(opt.min_split_rel * diag, 1e-6);
    const size_t max_steiner = std::min<size_t>(
        static_cast<size_t>(std::max(0, opt.max_steiner_points)),
        std::max<size_t>(4000, soup.verts.size())
    );
    const int max_rounds = std::max(1, opt.max_delaunay_rounds);

    auto run_delaunay = [&]() -> GEO::Delaunay_var {
        std::unique_lock<std::mutex> lock;
        if (!opt.enable_deterministic) {
            lock = std::unique_lock<std::mutex>(g_delaunay_mutex);
        }
        GEO::Delaunay_var del;
        if (opt.enable_deterministic) {
            del = GEO::Delaunay::create(3, "BDEL");
        } else {
            del = GEO::Delaunay::create(3, "PDEL");
            if (del.is_null()) del = GEO::Delaunay::create(3, "BDEL");
        }
        del->set_keeps_infinite(false);
        del->set_vertices(static_cast<GEO::index_t>(res.verts.size()), &res.verts[0][0]);
        return del;
    };

    TetStarIndex star;
    for (int r = 0; r < max_rounds; ++r) {
        res.rounds = r + 1;
        res.del = run_delaunay();
        star.Build(res.del, res.verts, false);

        std::vector<uint8_t> feat_hit(feat_edges.size(), 0);
        if (!feat_edges.empty()) {
            GEO::parallel_for(0, static_cast<GEO::index_t>(feat_edges.size()), [&](GEO::index_t i) {
                const uint64_t ek = feat_edges[i];
                feat_hit[i] = star.HasEdge(res.del, static_cast<uint32_t>(ek >> 32), static_cast<uint32_t>(ek & 0xFFFFFFFFULL)) ? 1 : 0;
            });
        }
        std::vector<uint8_t> curved_hit(curved_edges.size(), 0);
        if (!curved_edges.empty() && r < max_rounds - 1 && res.steiner_added < max_steiner) {
            GEO::parallel_for(0, static_cast<GEO::index_t>(curved_edges.size()), [&](GEO::index_t i) {
                const uint64_t ek = curved_edges[i];
                curved_hit[i] = star.HasEdge(res.del, static_cast<uint32_t>(ek >> 32), static_cast<uint32_t>(ek & 0xFFFFFFFFULL)) ? 1 : 0;
            });
        }

        size_t f_hits = 0;
        for (uint8_t h : feat_hit) f_hits += h;
        res.sharp_edge_recovery_ratio = feat_edges.empty() ? 1.0 : (static_cast<double>(f_hits) / static_cast<double>(feat_edges.size()));

        auto compute_face_rec = [&]() {
            std::vector<uint8_t> th(soup.tris.size(), 0);
            if (!soup.tris.empty()) {
                GEO::parallel_for(0, static_cast<GEO::index_t>(soup.tris.size()), [&](GEO::index_t i) {
                    const auto& t = soup.tris[i];
                    th[i] = star.HasFace(res.del, t.vertices[0], t.vertices[1], t.vertices[2]) ? 1 : 0;
                });
            }
            size_t cnt = 0;
            for (uint8_t h : th) cnt += h;
            res.face_recovery_ratio = soup.tris.empty() ? 1.0 : (static_cast<double>(cnt) / static_cast<double>(soup.tris.size()));
        };

        if (r == max_rounds - 1 || res.steiner_added >= max_steiner) {
            compute_face_rec();
            break;
        }

        std::unordered_map<uint64_t, uint32_t> edge_mid;
        edge_mid.reserve(feat_edges.size() / 2 + 64);
        const size_t before_steiner = res.steiner_added;

        auto request_edge_split = [&](uint32_t u, uint32_t v) {
            if (res.steiner_added >= max_steiner) return;
            const uint64_t ek = EdgeKey(u, v);
            if (edge_mid.count(ek) > 0) return;
            if (Norm(res.verts[u] - res.verts[v]) <= min_split_len) return;
            const uint32_t m = add_point((res.verts[u] + res.verts[v]) * 0.5);
            if (m != u && m != v) edge_mid[ek] = m;
        };

        for (size_t i = 0; i < feat_edges.size(); ++i) {
            if (feat_hit[i]) continue;
            const uint64_t ek = feat_edges[i];
            request_edge_split(static_cast<uint32_t>(ek >> 32), static_cast<uint32_t>(ek & 0xFFFFFFFFULL));
        }
        for (size_t i = 0; i < curved_edges.size(); ++i) {
            if (res.steiner_added >= max_steiner) break;
            if (curved_hit[i]) continue;
            const uint64_t ek = curved_edges[i];
            request_edge_split(static_cast<uint32_t>(ek >> 32), static_cast<uint32_t>(ek & 0xFFFFFFFFULL));
        }

        const size_t added_this_round = res.steiner_added - before_steiner;
        if (added_this_round == 0) {
            compute_face_rec();
            break;
        }

        auto propagate_edge_vec = [&](std::vector<uint64_t>& evec) {
            std::vector<uint64_t> nvec;
            nvec.reserve(evec.size() + edge_mid.size());
            for (uint64_t ek : evec) {
                auto it = edge_mid.find(ek);
                if (it == edge_mid.end()) {
                    nvec.push_back(ek);
                } else {
                    const uint32_t u = static_cast<uint32_t>(ek >> 32);
                    const uint32_t v = static_cast<uint32_t>(ek & 0xFFFFFFFFULL);
                    nvec.push_back(EdgeKey(u, it->second));
                    nvec.push_back(EdgeKey(it->second, v));
                }
            }
            std::sort(nvec.begin(), nvec.end());
            nvec.erase(std::unique(nvec.begin(), nvec.end()), nvec.end());
            evec.swap(nvec);
        };
        propagate_edge_vec(feat_edges);
        propagate_edge_vec(curved_edges);

        std::vector<Triangle> next_tris;
        next_tris.reserve(soup.tris.size() + edge_mid.size() * 2);
        for (const auto& t : soup.tris) {
            const uint32_t v0 = t.vertices[0];
            const uint32_t v1 = t.vertices[1];
            const uint32_t v2 = t.vertices[2];
            uint32_t m01 = UINT32_MAX;
            uint32_t m12 = UINT32_MAX;
            uint32_t m20 = UINT32_MAX;
            auto it0 = edge_mid.find(EdgeKey(v0, v1)); if (it0 != edge_mid.end()) m01 = it0->second;
            auto it1 = edge_mid.find(EdgeKey(v1, v2)); if (it1 != edge_mid.end()) m12 = it1->second;
            auto it2 = edge_mid.find(EdgeKey(v2, v0)); if (it2 != edge_mid.end()) m20 = it2->second;
            const int cnt = (m01 != UINT32_MAX) + (m12 != UINT32_MAX) + (m20 != UINT32_MAX);
            if (cnt == 0) {
                next_tris.push_back(t);
            } else if (cnt == 1) {
                uint32_t a = v0, b = v1, c = v2, m = m01;
                if (m12 != UINT32_MAX) { a = v1; b = v2; c = v0; m = m12; }
                else if (m20 != UINT32_MAX) { a = v2; b = v0; c = v1; m = m20; }
                next_tris.push_back({{a, m, c}, t.patch_id, t.contact_group});
                next_tris.push_back({{m, b, c}, t.patch_id, t.contact_group});
            } else if (cnt == 2) {
                uint32_t a = v0, b = v1, c = v2, mab = m01, mca = m20;
                if (m01 == UINT32_MAX) { a = v2; b = v0; c = v1; mab = m20; mca = m12; }
                else if (m20 == UINT32_MAX) { a = v1; b = v2; c = v0; mab = m12; mca = m01; }
                next_tris.push_back({{a, mab, mca}, t.patch_id, t.contact_group});
                if (Norm2(res.verts[mab] - res.verts[c]) <= Norm2(res.verts[b] - res.verts[mca])) {
                    next_tris.push_back({{mab, b, c}, t.patch_id, t.contact_group});
                    next_tris.push_back({{mab, c, mca}, t.patch_id, t.contact_group});
                } else {
                    next_tris.push_back({{mab, b, mca}, t.patch_id, t.contact_group});
                    next_tris.push_back({{b, c, mca}, t.patch_id, t.contact_group});
                }
            } else {
                next_tris.push_back({{v0, m01, m20}, t.patch_id, t.contact_group});
                next_tris.push_back({{m01, v1, m12}, t.patch_id, t.contact_group});
                next_tris.push_back({{m20, m12, v2}, t.patch_id, t.contact_group});
                next_tris.push_back({{m01, m12, m20}, t.patch_id, t.contact_group});
            }
        }
        soup.tris.swap(next_tris);

        if (r >= 2 && added_this_round < 10) {
            res.del = run_delaunay();
            star.Build(res.del, res.verts, false);
            compute_face_rec();
            break;
        }
    }

    res.input_face_map.reserve(soup.tris.size() * 2);
    for (const auto& t : soup.tris) {
        const TriKey tk = MakeTriKey(t.vertices[0], t.vertices[1], t.vertices[2]);
        auto it = res.input_face_map.find(tk);
        if (it == res.input_face_map.end()) {
            res.input_face_map[tk] = t.patch_id;
        } else if (it->second < 0 && t.patch_id >= 0) {
            it->second = t.patch_id;
        }
    }
    if (!opt.contact_rules.empty()) {
        res.refined_tris = std::move(soup.tris);
    }
    return res;
}

/// 精确定位包含三维查询点的四面体；若点落在外笼边缘则返回质心最近四面体。
uint32_t LocateTetForPoint(
    const GEO::Delaunay* del,
    const std::vector<Vec3>& verts,
    const std::vector<Vec3>& tcent,
    const Vec3& q
) {
    const GEO::index_t nt = del->nb_cells();
    if (nt == 0) return UINT32_MAX;

    auto point_in_tet = [&](GEO::index_t t) -> bool {
        const Vec3& p0 = verts[del->cell_vertex(t, 0)];
        const Vec3& p1 = verts[del->cell_vertex(t, 1)];
        const Vec3& p2 = verts[del->cell_vertex(t, 2)];
        const Vec3& p3 = verts[del->cell_vertex(t, 3)];
        const double vol6 = Dot(p1 - p0, Cross(p2 - p0, p3 - p0));
        if (std::abs(vol6) <= 1e-24) return false;
        const double sgn = (vol6 > 0.0) ? 1.0 : -1.0;
        const double eps = -1e-9 * std::abs(vol6);
        const double v0 = Dot(p1 - q, Cross(p2 - q, p3 - q)) * sgn;
        const double v1 = Dot(p2 - q, Cross(p0 - q, p3 - q)) * sgn;
        const double v2 = Dot(p0 - q, Cross(p1 - q, p3 - q)) * sgn;
        const double v3 = Dot(p1 - p0, Cross(p2 - p0, q - p0)) * sgn;
        return (v0 >= eps && v1 >= eps && v2 >= eps && v3 >= eps);
    };

    const GEO::index_t nv = del->nearest_vertex(q.data());
    double best_d2 = std::numeric_limits<double>::infinity();
    uint32_t best_t = 0;
    for (GEO::index_t t = 0; t < nt; ++t) {
        const bool touches_nv = (del->cell_vertex(t, 0) == nv || del->cell_vertex(t, 1) == nv ||
                                 del->cell_vertex(t, 2) == nv || del->cell_vertex(t, 3) == nv);
        if (touches_nv && point_in_tet(t)) {
            return static_cast<uint32_t>(t);
        }
        const double d2 = Norm2(tcent[t] - q);
        if (d2 < best_d2) {
            best_d2 = d2;
            best_t = static_cast<uint32_t>(t);
        }
    }
    if (point_in_tet(best_t)) {
        return best_t;
    }
    // 局部全检（处理极狭长四面体）
    for (GEO::index_t t = 0; t < nt; ++t) {
        if (point_in_tet(t)) {
            return static_cast<uint32_t>(t);
        }
    }
    return best_t;
}

struct BoundaryTri {
    uint32_t v[3];
    uint32_t in_tet;
    uint32_t out_tet;
};

std::vector<BoundaryTri> ExtractBoundary(
    const GEO::Delaunay* del,
    const std::vector<Vec3>& verts,
    const std::vector<uint8_t>& in_tet
) {
    std::vector<BoundaryTri> out;
    const GEO::index_t nt = del->nb_cells();
    for (GEO::index_t t = 0; t < nt; ++t) {
        if (!in_tet[t]) continue;
        const uint32_t tv[4] = {
            del->cell_vertex(t, 0), del->cell_vertex(t, 1),
            del->cell_vertex(t, 2), del->cell_vertex(t, 3)
        };
        for (GEO::index_t lf = 0; lf < 4; ++lf) {
            const GEO::index_t nb = del->cell_adjacent(t, lf);
            const bool nb_in = (nb != GEO::NO_INDEX && nb < nt && in_tet[nb]);
            if (nb_in) continue;
            uint32_t a = tv[(lf + 1) & 3];
            uint32_t b = tv[(lf + 2) & 3];
            uint32_t c = tv[(lf + 3) & 3];
            const uint32_t opp = tv[lf];
            const Vec3 cr = Cross(verts[b] - verts[a], verts[c] - verts[a]);
            const double d = Dot(cr, verts[opp] - verts[a]);
            if (d > 0.0) {
                std::swap(b, c);
            } else if (d == 0.0) {
                const GEO::Sign s = GEO::PCK::orient_3d(verts[a].data(), verts[b].data(), verts[c].data(), verts[opp].data());
                if (s == GEO::POSITIVE) std::swap(b, c);
            }
            out.push_back({{a, b, c}, static_cast<uint32_t>(t), (nb == GEO::NO_INDEX ? UINT32_MAX : static_cast<uint32_t>(nb))});
        }
    }
    return out;
}

struct ManifoldFixStats {
    size_t passes = 0;
    size_t nm_edge_flips = 0;
    size_t nm_vert_flips = 0;
};

ManifoldFixStats Enforce2ManifoldIncremental(
    const GEO::Delaunay* del,
    const TetStarIndex& star,
    const std::vector<uint8_t>& is_outer,
    std::vector<uint8_t>& in_tet
) {
    ManifoldFixStats st;
    const GEO::index_t nt = del->nb_cells();
    const size_t nv = star.v_off.size() - 1;

    std::queue<uint64_t> q_edges;
    std::unordered_set<uint64_t> in_q_edges;
    in_q_edges.reserve(nv * 2 + 64);
    std::queue<uint32_t> q_verts;
    std::vector<uint8_t> in_q_verts(nv, 0);
    std::unordered_map<uint64_t, int> edge_visits;

    auto enqueue_edge = [&](uint32_t a, uint32_t b) {
        const uint64_t ek = EdgeKey(a, b);
        if (in_q_edges.insert(ek).second) q_edges.push(ek);
    };
    auto enqueue_vert = [&](uint32_t v) {
        if (!in_q_verts[v]) {
            in_q_verts[v] = 1;
            q_verts.push(v);
        }
    };
    auto flip_tet = [&](uint32_t t, uint8_t new_val) {
        if (in_tet[t] == new_val) return;
        in_tet[t] = new_val;
        const uint32_t v[4] = {
            del->cell_vertex(t, 0), del->cell_vertex(t, 1),
            del->cell_vertex(t, 2), del->cell_vertex(t, 3)
        };
        for (int i = 0; i < 4; ++i) enqueue_vert(v[i]);
        enqueue_edge(v[0], v[1]);
        enqueue_edge(v[0], v[2]);
        enqueue_edge(v[0], v[3]);
        enqueue_edge(v[1], v[2]);
        enqueue_edge(v[1], v[3]);
        enqueue_edge(v[2], v[3]);
    };

    for (GEO::index_t t = 0; t < nt; ++t) {
        if (!in_tet[t]) continue;
        const uint32_t tv[4] = {
            del->cell_vertex(t, 0), del->cell_vertex(t, 1),
            del->cell_vertex(t, 2), del->cell_vertex(t, 3)
        };
        for (GEO::index_t lf = 0; lf < 4; ++lf) {
            const GEO::index_t nb = del->cell_adjacent(t, lf);
            if (nb != GEO::NO_INDEX && nb < nt && in_tet[nb]) continue;
            const uint32_t a = tv[(lf + 1) & 3];
            const uint32_t b = tv[(lf + 2) & 3];
            const uint32_t c = tv[(lf + 3) & 3];
            enqueue_vert(a);
            enqueue_vert(b);
            enqueue_vert(c);
            enqueue_edge(a, b);
            enqueue_edge(b, c);
            enqueue_edge(c, a);
        }
    }

    std::vector<uint32_t> member_stamp(nt, 0);
    std::vector<uint32_t> vis_stamp(nt, 0);
    uint32_t cur_mem = 0;
    uint32_t cur_vis = 0;
    std::vector<uint32_t> inc;
    std::vector<uint32_t> bfs_q;
    inc.reserve(64);
    bfs_q.reserve(128);

    auto next_mem = [&]() {
        if (++cur_mem == 0) {
            std::fill(member_stamp.begin(), member_stamp.end(), 0);
            cur_mem = 1;
        }
        return cur_mem;
    };
    auto next_vis = [&]() {
        if (++cur_vis == 0) {
            std::fill(vis_stamp.begin(), vis_stamp.end(), 0);
            cur_vis = 1;
        }
        return cur_vis;
    };

    while (!q_edges.empty() || !q_verts.empty()) {
        while (!q_edges.empty()) {
            const uint64_t ek = q_edges.front();
            q_edges.pop();
            in_q_edges.erase(ek);

            const uint32_t u = static_cast<uint32_t>(ek >> 32);
            const uint32_t v = static_cast<uint32_t>(ek & 0xFFFFFFFFULL);
            const uint32_t s_v = ((star.v_off[u + 1] - star.v_off[u]) <= (star.v_off[v + 1] - star.v_off[v])) ? u : v;
            const uint32_t o_v = (s_v == u) ? v : u;

            inc.clear();
            const uint32_t ms = next_mem();
            size_t in_cnt = 0;
            for (uint32_t idx = star.v_off[s_v]; idx < star.v_off[s_v + 1]; ++idx) {
                const uint32_t t = star.v_tets[idx];
                if (del->cell_vertex(t, 0) == o_v || del->cell_vertex(t, 1) == o_v ||
                    del->cell_vertex(t, 2) == o_v || del->cell_vertex(t, 3) == o_v) {
                    inc.push_back(t);
                    member_stamp[t] = ms;
                    if (in_tet[t]) ++in_cnt;
                }
            }
            if (in_cnt == 0 || in_cnt == inc.size()) continue;

            auto find_wedges = [&](uint8_t label) {
                std::vector<std::vector<uint32_t>> wedges;
                const uint32_t vs = next_vis();
                for (uint32_t t0 : inc) {
                    if (in_tet[t0] != label || vis_stamp[t0] == vs) continue;
                    std::vector<uint32_t> w;
                    bfs_q.clear();
                    vis_stamp[t0] = vs;
                    bfs_q.push_back(t0);
                    for (size_t qi = 0; qi < bfs_q.size(); ++qi) {
                        const uint32_t c = bfs_q[qi];
                        w.push_back(c);
                        for (GEO::index_t lf = 0; lf < 4; ++lf) {
                            const GEO::index_t nb = del->cell_adjacent(c, lf);
                            if (nb == GEO::NO_INDEX || nb >= nt) continue;
                            const uint32_t nb32 = static_cast<uint32_t>(nb);
                            if (in_tet[nb32] == label && member_stamp[nb32] == ms && vis_stamp[nb32] != vs) {
                                vis_stamp[nb32] = vs;
                                bfs_q.push_back(nb32);
                            }
                        }
                    }
                    wedges.push_back(std::move(w));
                }
                return wedges;
            };

            auto in_w = find_wedges(1);
            auto out_w = find_wedges(0);
            if (in_w.size() <= 1 && out_w.size() <= 1) continue;

            const int visits = ++edge_visits[ek];
            const bool allow_fill = (visits == 1 && out_w.size() > 1);
            double best_in_v = std::numeric_limits<double>::infinity();
            int best_in_idx = -1;
            for (int i = 0; i < static_cast<int>(in_w.size()); ++i) {
                double sv = 0.0;
                for (uint32_t t : in_w[i]) sv += star.t_vol[t];
                if (sv < best_in_v) { best_in_v = sv; best_in_idx = i; }
            }
            double best_out_v = std::numeric_limits<double>::infinity();
            int best_out_idx = -1;
            if (allow_fill) {
                for (int i = 0; i < static_cast<int>(out_w.size()); ++i) {
                    bool touches_outer = false;
                    double sv = 0.0;
                    for (uint32_t t : out_w[i]) {
                        if (is_outer[t]) touches_outer = true;
                        sv += star.t_vol[t];
                    }
                    if (!touches_outer && sv < best_out_v) { best_out_v = sv; best_out_idx = i; }
                }
            }
            ++st.passes;
            if (best_out_idx >= 0 && best_out_v < best_in_v * 0.5) {
                for (uint32_t t : out_w[best_out_idx]) { flip_tet(t, 1); ++st.nm_edge_flips; }
            } else if (best_in_idx >= 0) {
                for (uint32_t t : in_w[best_in_idx]) { flip_tet(t, 0); ++st.nm_edge_flips; }
            }
        }

        if (q_verts.empty()) break;
        const uint32_t v = q_verts.front();
        q_verts.pop();
        in_q_verts[v] = 0;

        const uint32_t beg = star.v_off[v];
        const uint32_t end = star.v_off[v + 1];
        size_t in_cnt = 0;
        for (uint32_t idx = beg; idx < end; ++idx) {
            if (in_tet[star.v_tets[idx]]) ++in_cnt;
        }
        if (in_cnt == 0 || in_cnt == (end - beg)) continue;

        auto star_comps = [&](uint8_t label) {
            const uint32_t ms = next_mem();
            for (uint32_t idx = beg; idx < end; ++idx) {
                const uint32_t t = star.v_tets[idx];
                if (in_tet[t] == label) member_stamp[t] = ms;
            }
            std::vector<std::vector<uint32_t>> comps;
            const uint32_t vs = next_vis();
            for (uint32_t idx = beg; idx < end; ++idx) {
                const uint32_t t0 = star.v_tets[idx];
                if (member_stamp[t0] != ms || vis_stamp[t0] == vs) continue;
                std::vector<uint32_t> comp;
                bfs_q.clear();
                vis_stamp[t0] = vs;
                bfs_q.push_back(t0);
                for (size_t qi = 0; qi < bfs_q.size(); ++qi) {
                    const uint32_t c = bfs_q[qi];
                    comp.push_back(c);
                    for (GEO::index_t lf = 0; lf < 4; ++lf) {
                        if (del->cell_vertex(c, lf) == v) continue;
                        const GEO::index_t nb = del->cell_adjacent(c, lf);
                        if (nb == GEO::NO_INDEX || nb >= nt) continue;
                        const uint32_t nb32 = static_cast<uint32_t>(nb);
                        if (member_stamp[nb32] == ms && vis_stamp[nb32] != vs) {
                            vis_stamp[nb32] = vs;
                            bfs_q.push_back(nb32);
                        }
                    }
                }
                comps.push_back(std::move(comp));
            }
            return comps;
        };

        auto in_c = star_comps(1);
        if (in_c.size() > 1) {
            int keep = 0;
            double max_v = -1.0;
            for (int i = 0; i < static_cast<int>(in_c.size()); ++i) {
                double sv = 0.0;
                for (uint32_t t : in_c[i]) sv += star.t_vol[t];
                if (sv > max_v) { max_v = sv; keep = i; }
            }
            ++st.passes;
            for (int i = 0; i < static_cast<int>(in_c.size()); ++i) {
                if (i == keep) continue;
                for (uint32_t t : in_c[i]) { flip_tet(t, 0); ++st.nm_vert_flips; }
            }
            continue;
        }

        auto out_c = star_comps(0);
        if (out_c.size() > 1) {
            uint32_t best_t = UINT32_MAX;
            double min_v = std::numeric_limits<double>::infinity();
            for (uint32_t idx = beg; idx < end; ++idx) {
                const uint32_t t = star.v_tets[idx];
                if (!in_tet[t]) continue;
                bool touches_out = false;
                for (GEO::index_t lf = 0; lf < 4; ++lf) {
                    if (del->cell_vertex(t, lf) == v) continue;
                    const GEO::index_t nb = del->cell_adjacent(t, lf);
                    if (nb == GEO::NO_INDEX || nb >= nt || !in_tet[nb]) { touches_out = true; break; }
                }
                if (touches_out && star.t_vol[t] < min_v) { min_v = star.t_vol[t]; best_t = t; }
            }
            if (best_t != UINT32_MAX) {
                ++st.passes;
                flip_tet(best_t, 0);
                ++st.nm_vert_flips;
            }
        }
    }
    return st;
}

size_t AuditAndPeelFloat32SelfIntersections(
    const GEO::Delaunay* del,
    const std::vector<Vec3>& world_verts,
    const TetStarIndex& star,
    const std::vector<uint8_t>& is_outer,
    double world_diag,
    std::vector<uint8_t>& in_tet,
    ManifoldFixStats& mf_stats
) {
    size_t peeled_total = 0;
    const double eps_box = std::max(1e-6 * world_diag, 1e-9);
    std::vector<GEO::index_t> vmap(world_verts.size(), GEO::NO_INDEX);

    for (int round = 0; round < 15; ++round) {
        auto btris = ExtractBoundary(del, world_verts, in_tet);
        if (btris.empty()) break;

        GEO::Mesh geo_m;
        std::vector<uint32_t> touched_v;
        touched_v.reserve(btris.size());
        for (const auto& bt : btris) {
            for (int k = 0; k < 3; ++k) {
                const uint32_t gv = bt.v[k];
                if (vmap[gv] == GEO::NO_INDEX) {
                    const GEO::index_t nv = geo_m.vertices.create_vertex();
                    const Vec3 q = QuantizeFloat32(world_verts[gv]);
                    double* p = geo_m.vertices.point_ptr(nv);
                    p[0] = q[0];
                    p[1] = q[1];
                    p[2] = q[2];
                    vmap[gv] = nv;
                    touched_v.push_back(gv);
                }
            }
        }

        geo_m.facets.create_triangles(static_cast<GEO::index_t>(btris.size()));
        std::vector<uint32_t> bad_tets;
        for (size_t i = 0; i < btris.size(); ++i) {
            const GEO::index_t v0 = vmap[btris[i].v[0]];
            const GEO::index_t v1 = vmap[btris[i].v[1]];
            const GEO::index_t v2 = vmap[btris[i].v[2]];
            geo_m.facets.set_vertex(static_cast<GEO::index_t>(i), 0, v0);
            geo_m.facets.set_vertex(static_cast<GEO::index_t>(i), 1, v1);
            geo_m.facets.set_vertex(static_cast<GEO::index_t>(i), 2, v2);
            if (v0 == v1 || v1 == v2 || v2 == v0) {
                bad_tets.push_back(btris[i].in_tet);
            } else {
                const GEO::vec3& p0 = geo_m.vertices.point(v0);
                const GEO::vec3& p1 = geo_m.vertices.point(v1);
                const GEO::vec3& p2 = geo_m.vertices.point(v2);
                if (GEO::length2(GEO::cross(p1 - p0, p2 - p0)) == 0.0) {
                    bad_tets.push_back(btris[i].in_tet);
                }
            }
        }
        for (uint32_t gv : touched_v) vmap[gv] = GEO::NO_INDEX;

        GEO::MeshFacetsAABB aabb(geo_m, GEO::AABB_INDIRECT);
        aabb.enlarge_boxes(eps_box);
        std::mutex bad_mtx;
        aabb.compute_facet_bbox_intersections(
            [&](GEO::index_t f1, GEO::index_t f2) {
                if (f1 == f2) return;
                const GEO::index_t a0 = geo_m.facets.vertex(f1, 0);
                const GEO::index_t a1 = geo_m.facets.vertex(f1, 1);
                const GEO::index_t a2 = geo_m.facets.vertex(f1, 2);
                const GEO::index_t b0 = geo_m.facets.vertex(f2, 0);
                const GEO::index_t b1 = geo_m.facets.vertex(f2, 1);
                const GEO::index_t b2 = geo_m.facets.vertex(f2, 2);
                bool hit = false;
                if (MakeTriKey(a0, a1, a2) == MakeTriKey(b0, b1, b2)) {
                    hit = true;
                } else {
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
                }
                if (hit) {
                    const uint32_t t1 = btris[f1].in_tet;
                    const uint32_t t2 = btris[f2].in_tet;
                    std::lock_guard<std::mutex> lk(bad_mtx);
                    bad_tets.push_back((star.t_vol[t1] <= star.t_vol[t2]) ? t1 : t2);
                }
            },
            true
        );

        if (bad_tets.empty()) break;
        std::sort(bad_tets.begin(), bad_tets.end());
        bad_tets.erase(std::unique(bad_tets.begin(), bad_tets.end()), bad_tets.end());

        size_t peeled = 0;
        for (uint32_t t : bad_tets) {
            if (in_tet[t]) {
                in_tet[t] = 0;
                ++peeled;
                ++peeled_total;
            }
        }
        if (peeled == 0) break;
        const auto m2 = Enforce2ManifoldIncremental(del, star, is_outer, in_tet);
        mf_stats.passes += m2.passes;
        mf_stats.nm_edge_flips += m2.nm_edge_flips;
        mf_stats.nm_vert_flips += m2.nm_vert_flips;
    }
    return peeled_total;
}

void PushDiagnostic(
    WrapReport& report,
    DiagnosticSeverity severity,
    const std::string& code,
    const std::string& message,
    size_t affected = 0,
    size_t ref = 0,
    double threshold = 0.0,
    const std::string& unit = ""
) {
    Diagnostic d;
    d.severity = severity;
    d.code = code;
    d.layer = "core";
    d.message = message;
    d.affected_count = affected;
    d.reference_count = ref;
    d.threshold_value = threshold;
    d.unit = unit;
    report.diagnostics.push_back(std::move(d));
}

}  // 命名空间

void InitializeGeoRuntime() {
    std::call_once(g_geo_init_flag, []() {
        GEO::initialize(GEO::GEOGRAM_INSTALL_NONE);
        GEO::Logger::instance()->unregister_all_clients();
        GEO::Logger::instance()->set_quiet(true);
        GEO::CmdLine::import_arg_group("standard");
        GEO::CmdLine::import_arg_group("algo");
    });
}

WrapReport ExecuteWrapSurface(
    const SurfaceMesh& raw_input,
    bool has_input_patch_ids,
    const WrapOptions& opt
) {
    InitializeGeoRuntime();

    // RAII 确定性护栏：锁定单线程与固定随机种子，确保 SHA-256 逐字节复现
    struct DeterministicGuard {
        bool active = false;
        bool prev_mt = true;
        std::unique_lock<std::mutex> lock;
        explicit DeterministicGuard(bool enable) : active(enable) {
            if (active) {
                lock = std::unique_lock<std::mutex>(g_delaunay_mutex);
                prev_mt = GEO::Process::multithreading_enabled();
                GEO::Process::enable_multithreading(false);
                GEO::Numeric::random_reset(20261221);
            }
        }
        ~DeterministicGuard() {
            if (active) {
                GEO::Process::enable_multithreading(prev_mt);
            }
        }
    } det_guard(opt.enable_deterministic);

    WrapReport res;
    if (opt.mincut_solver == MinCutSolverKind::DinicCsr) {
        res.mincut_solver_name = "dinic_csr";
    } else if (opt.mincut_solver == MinCutSolverKind::PersistencyDinic) {
        res.mincut_solver_name = "persistency_dinic";
    } else {
        res.mincut_solver_name = "persistency_hlpp";
    }
    res.input_vertex_count = raw_input.verts.size();
    res.input_triangle_count = raw_input.tris.size();

    auto fail_with = [&](StatusCode st, const std::string& code, const std::string& msg) -> WrapReport {
        res.status = st;
        res.status_code = ToStableStatusCode(st);
        res.output_mesh = SurfaceMesh{};
        PushDiagnostic(res, DiagnosticSeverity::Error, code, msg);
        return res;
    };

    if (raw_input.verts.empty() || raw_input.tris.empty()) {
        return fail_with(StatusCode::EmptyMesh, "empty_input", "输入表面网格为空，无法执行水密包裹。");
    }

    const auto t_all0 = std::chrono::steady_clock::now();

    // === Stage 0: 坐标归一化至 [-1, 1]^3 ===
    SurfaceMesh raw_norm = raw_input;
    raw_norm.ComputeBounds();
    const NormTransform tf = NormTransform::FromMesh(raw_norm, opt.enable_coord_normalization);
    res.norm_origin = tf.origin;
    res.norm_scale = tf.scale;
    if (tf.active) {
        for (auto& v : raw_norm.verts) v = tf.ToNorm(v);
        raw_norm.ComputeBounds();
    }

    // === Stage 1: 微焊去重 + MST/Embree 朝向修复 + 悬空薄片剔除 + Geogram 精确共细化 ===
    const auto t0 = std::chrono::steady_clock::now();
    SurfaceMesh clean = SanitizeAndDedup(raw_norm, tf, opt.weld_rel);
    if (clean.tris.empty()) {
        return fail_with(StatusCode::EmptyMesh, "empty_after_sanitize", "微焊去重后无有效非退化三角形。");
    }

    const auto ost = ReorientAndPruneStraySheets(clean, opt.enable_baffle_pruning);
    res.clean_vertex_count = clean.verts.size();
    res.clean_triangle_count = clean.tris.size();
    res.orient_component_count = ost.components;
    res.orient_mst_flip_count = ost.flipped_faces_mst;
    res.orient_visibility_flip_count = ost.flipped_components_vis;
    res.pruned_baffle_count = ost.pruned_baffle_tris;

    Eigen::MatrixXd vd;
    Eigen::MatrixXf vf;
    Eigen::MatrixXi f_mat;
    BuildEigenMesh(clean, vd, vf, f_mat);
    igl::embree::EmbreeIntersector ei;
    ei.init(vf, f_mat);
    igl::WindingNumberAntipodalScene<double> wn_scene(vd, f_mat);

    SurfaceMesh arr = ExactCorefineGeogram(clean, tf);
    if (arr.tris.empty()) {
        return fail_with(StatusCode::TopologyFailure, "empty_after_corefine", "精确共细化后未产生有效三角排列。");
    }
    res.arrangement_vertex_count = arr.verts.size();
    res.arrangement_triangle_count = arr.tris.size();
    const auto t1 = std::chrono::steady_clock::now();
    res.timing.stage1_seconds = std::chrono::duration<double>(t1 - t0).count();

    // === Stage 2: 紧凑星型索引约束 3D Delaunay ===
    auto del_res = BuildConformingDelaunay(std::move(arr), tf, opt);
    res.delaunay_vertex_count = del_res.verts.size();
    res.delaunay_tet_count = del_res.del->nb_cells();
    res.steiner_added_count = del_res.steiner_added;
    res.delaunay_round_count = del_res.rounds;
    res.sharp_edge_recovery_ratio = del_res.sharp_edge_recovery_ratio;
    res.face_recovery_ratio = del_res.face_recovery_ratio;
    const auto t2 = std::chrono::steady_clock::now();
    res.timing.stage2_seconds = std::chrono::duration<double>(t2 - t1).count();

    // 构建只读归一化 clean AABB（供 Stage 3 与 Stage 6 并发安全查询）
    GEO::Mesh clean_geo;
    clean_geo.vertices.create_vertices(static_cast<GEO::index_t>(clean.verts.size()));
    for (size_t i = 0; i < clean.verts.size(); ++i) {
        double* p = clean_geo.vertices.point_ptr(static_cast<GEO::index_t>(i));
        p[0] = clean.verts[i][0];
        p[1] = clean.verts[i][1];
        p[2] = clean.verts[i][2];
    }
    clean_geo.facets.create_triangles(static_cast<GEO::index_t>(clean.tris.size()));
    std::vector<Vec3> clean_fn(clean.tris.size());
    for (size_t i = 0; i < clean.tris.size(); ++i) {
        clean_geo.facets.set_vertex(static_cast<GEO::index_t>(i), 0, clean.tris[i].vertices[0]);
        clean_geo.facets.set_vertex(static_cast<GEO::index_t>(i), 1, clean.tris[i].vertices[1]);
        clean_geo.facets.set_vertex(static_cast<GEO::index_t>(i), 2, clean.tris[i].vertices[2]);
        const Vec3 cr = Cross(clean.verts[clean.tris[i].vertices[1]] - clean.verts[clean.tris[i].vertices[0]],
                              clean.verts[clean.tris[i].vertices[2]] - clean.verts[clean.tris[i].vertices[0]]);
        const double l = Norm(cr);
        clean_fn[i] = (l > 1e-18) ? (cr * (1.0 / l)) : Vec3{0.0, 0.0, 1.0};
    }
    GEO::MeshFacetsAABB clean_aabb(clean_geo, GEO::AABB_INDIRECT);

    // === Stage 3: 混合 Antipodal/Embree 场 + 曲面防粘连 + 种子点/微缝控制 + 24-bit Persistency-HLPP 最小割 ===
    const GEO::Delaunay* del = del_res.del;
    const GEO::index_t nt = del->nb_cells();
    const double diag = clean.bbox_diag;
    const double inv_d2 = 1.0 / (diag * diag);
    const double inv_d3 = 1.0 / (diag * diag * diag);

    std::vector<uint8_t> is_outer(nt, 0);
    std::vector<uint8_t> in_tet(nt, 0);

    {
        const auto ts3_0 = std::chrono::steady_clock::now();
        std::vector<Vec3> tcent(nt);
        std::vector<double> tvol(nt, 0.0);
        std::vector<uint32_t> inner_ids;
        inner_ids.reserve(nt);

        for (GEO::index_t t = 0; t < nt; ++t) {
            const uint32_t v0 = del->cell_vertex(t, 0);
            const uint32_t v1 = del->cell_vertex(t, 1);
            const uint32_t v2 = del->cell_vertex(t, 2);
            const uint32_t v3 = del->cell_vertex(t, 3);
            const Vec3& p0 = del_res.verts[v0];
            const Vec3& p1 = del_res.verts[v1];
            const Vec3& p2 = del_res.verts[v2];
            const Vec3& p3 = del_res.verts[v3];
            tcent[t] = (p0 + p1 + p2 + p3) * 0.25;
            tvol[t] = std::abs(Dot(p1 - p0, Cross(p2 - p0, p3 - p0))) / 6.0;
            bool outer = del_res.is_cage[v0] || del_res.is_cage[v1] || del_res.is_cage[v2] || del_res.is_cage[v3];
            if (!outer) {
                for (GEO::index_t k = 0; k < 4; ++k) {
                    if (del->cell_adjacent(t, k) == GEO::NO_INDEX) { outer = true; break; }
                }
            }
            is_outer[t] = outer ? 1 : 0;
            if (!outer) inner_ids.push_back(static_cast<uint32_t>(t));
        }

        Eigen::MatrixXd q_pts(static_cast<Eigen::Index>(inner_ids.size()), 3);
        for (size_t i = 0; i < inner_ids.size(); ++i) {
            const Vec3& c = tcent[inner_ids[i]];
            q_pts(i, 0) = c[0];
            q_pts(i, 1) = c[1];
            q_pts(i, 2) = c[2];
        }
        Eigen::VectorXd winding_vals;
        if (!inner_ids.empty()) {
            // 自适应绕数引擎：开放边界段 <= 1000 时采用精确 Antipodal；重度裂口/T-junction 汤切换至 Barill 4-way SIMD BVH (O((F+Q) log F))
            if (wn_scene.num_boundary_segments() <= 1000) {
                wn_scene.winding_number(ei, q_pts, winding_vals);
            } else {
                igl::FastWindingNumberBVH fwn_bvh;
                igl::fast_winding_number(vd, f_mat, 2, fwn_bvh);
                igl::fast_winding_number(fwn_bvh, 2.0f, q_pts, winding_vals);
            }
        }

        const int n_vis_dirs = (inner_ids.size() > 200000) ? 10 : 16;
        const auto vis_dirs = FibonacciSphereDirs(n_vis_dirs);
        std::vector<float> vis_frac(inner_ids.size(), 1.0f);
        if (!inner_ids.empty()) {
            GEO::parallel_for(0, static_cast<GEO::index_t>(inner_ids.size()), [&](GEO::index_t idx) {
                const Vec3& c = tcent[inner_ids[idx]];
                const Eigen::RowVector3f orig(static_cast<float>(c[0]), static_cast<float>(c[1]), static_cast<float>(c[2]));
                int escaped = 0;
                igl::Hit<float> hit;
                for (const auto& d : vis_dirs) {
                    const Eigen::RowVector3f df(static_cast<float>(d[0]), static_cast<float>(d[1]), static_cast<float>(d[2]));
                    if (!ei.intersectRay(orig, df, hit)) ++escaped;
                }
                vis_frac[idx] = static_cast<float>(escaped) / static_cast<float>(vis_dirs.size());
            });
        }
        const auto ts3_1 = std::chrono::steady_clock::now();
        res.timing.stage3_winding_vis_seconds = std::chrono::duration<double>(ts3_1 - ts3_0).count();

        // 升级版 One-Group / Two-Group 非平行弯曲薄壁防粘连检测
        std::vector<uint8_t> contact_barrier(nt, 0);
        if (!opt.contact_rules.empty() && !del_res.refined_tris.empty()) {
            const size_t nverts = del_res.verts.size();
            std::vector<std::vector<int32_t>> v_groups(nverts);
            std::vector<Vec3> v_norm(nverts, {0.0, 0.0, 0.0});
            bool need_one_group_adj = false;
            for (const auto& r : opt.contact_rules) {
                if (r.mode == ContactPreventionMode::OneGroup) need_one_group_adj = true;
            }
            std::vector<std::vector<uint32_t>> surf_adj;
            if (need_one_group_adj) surf_adj.resize(nverts);

            for (const auto& t : del_res.refined_tris) {
                const Vec3 cr = Cross(del_res.verts[t.vertices[1]] - del_res.verts[t.vertices[0]],
                                      del_res.verts[t.vertices[2]] - del_res.verts[t.vertices[0]]);
                for (int k = 0; k < 3; ++k) {
                    const uint32_t u = t.vertices[k];
                    const uint32_t v = t.vertices[(k + 1) % 3];
                    v_groups[u].push_back(t.contact_group);
                    v_norm[u] = v_norm[u] + cr;
                    if (need_one_group_adj) {
                        surf_adj[u].push_back(v);
                        surf_adj[v].push_back(u);
                    }
                }
            }
            for (size_t i = 0; i < nverts; ++i) {
                auto& g = v_groups[i];
                std::sort(g.begin(), g.end());
                g.erase(std::unique(g.begin(), g.end()), g.end());
                const double l = Norm(v_norm[i]);
                if (l > 1e-18) v_norm[i] = v_norm[i] * (1.0 / l);
                if (need_one_group_adj) {
                    auto& nb = surf_adj[i];
                    std::sort(nb.begin(), nb.end());
                    nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
                }
            }

            auto has_only_group = [&](uint32_t v, int32_t g) {
                return v_groups[v].size() == 1 && v_groups[v][0] == g;
            };
            auto is_surf_near_2ring = [&](uint32_t u, uint32_t v) {
                if (!need_one_group_adj) return false;
                if (std::binary_search(surf_adj[u].begin(), surf_adj[u].end(), v)) return true;
                for (uint32_t mid : surf_adj[u]) {
                    if (std::binary_search(surf_adj[mid].begin(), surf_adj[mid].end(), v)) return true;
                }
                return false;
            };

            for (size_t idx = 0; idx < inner_ids.size(); ++idx) {
                const uint32_t t = inner_ids[idx];
                const uint32_t tv[4] = {
                    del->cell_vertex(t, 0), del->cell_vertex(t, 1),
                    del->cell_vertex(t, 2), del->cell_vertex(t, 3)
                };
                for (const auto& rule : opt.contact_rules) {
                    const double gap_lim = rule.gap_tolerance_rel * diag;
                    if (rule.mode == ContactPreventionMode::TwoGroup) {
                        // 计算跨组最小顶点对间距（克服斜四面体 max_elen 在弯曲薄壁楔形区的漏检）
                        double min_cross = std::numeric_limits<double>::infinity();
                        for (int a = 0; a < 4; ++a) {
                            if (!has_only_group(tv[a], rule.group_a)) continue;
                            for (int b = 0; b < 4; ++b) {
                                if (!has_only_group(tv[b], rule.group_b)) continue;
                                const double d = Norm(del_res.verts[tv[a]] - del_res.verts[tv[b]]);
                                if (d < min_cross) min_cross = d;
                            }
                        }
                        if (min_cross <= gap_lim) {
                            contact_barrier[t] = 1;
                            ++res.contact_barrier_tet_count;
                            break;
                        }
                    } else {
                        const double cos_opp = std::cos(rule.min_opposing_angle_deg * kPi / 180.0);
                        bool opp_pair = false;
                        for (int a = 0; a < 4 && !opp_pair; ++a) {
                            if (!has_only_group(tv[a], rule.group_a)) continue;
                            for (int b = a + 1; b < 4; ++b) {
                                if (!has_only_group(tv[b], rule.group_a)) continue;
                                if (Norm(del_res.verts[tv[a]] - del_res.verts[tv[b]]) > gap_lim) continue;
                                if (is_surf_near_2ring(tv[a], tv[b])) continue;
                                if (Dot(v_norm[tv[a]], v_norm[tv[b]]) <= cos_opp) {
                                    opp_pair = true;
                                    break;
                                }
                            }
                        }
                        const double w_val = std::isfinite(winding_vals[idx]) ? winding_vals[idx] : 0.0;
                        if (opp_pair && (vis_frac[idx] > 0.03f || w_val < 0.48)) {
                            contact_barrier[t] = 1;
                            ++res.contact_barrier_tet_count;
                            break;
                        }
                    }
                }
            }
            std::vector<Triangle>().swap(del_res.refined_tris);
        }

        // 种子点映射至四面体硬约束（ExteriorFluid -> -1 汇侧，InteriorSolid -> +1 源侧）
        std::vector<int8_t> pinned(nt, 0);
        for (GEO::index_t t = 0; t < nt; ++t) {
            if (is_outer[t] || contact_barrier[t]) {
                pinned[t] = -1;
            }
        }
        std::vector<uint32_t> ext_seed_tets;
        std::vector<uint32_t> int_seed_tets;
        for (const auto& sp : opt.seed_points) {
            const Vec3 p_norm = tf.ToNorm(sp.position);
            const uint32_t tid = LocateTetForPoint(del, del_res.verts, tcent, p_norm);
            if (tid == UINT32_MAX || tid >= nt) continue;
            if (sp.role == SeedPointRole::ExteriorFluid) {
                pinned[tid] = -1;
                ext_seed_tets.push_back(tid);
            } else {
                if (!is_outer[tid] && !contact_barrier[tid]) {
                    pinned[tid] = 1;
                    int_seed_tets.push_back(tid);
                }
            }
        }

        // 混合 Antipodal Winding 与 Embree 可见性体项得分
        size_t pos_w_cnt = 0;
        size_t occ_cnt = 0;
        for (size_t i = 0; i < inner_ids.size(); ++i) {
            if (std::isfinite(winding_vals[i]) && winding_vals[i] > 0.5) ++pos_w_cnt;
            if (vis_frac[i] < 0.10f) ++occ_cnt;
        }
        const bool unoriented_fallback = (!inner_ids.empty() && pos_w_cnt * 100 < inner_ids.size() && occ_cnt * 50 > inner_ids.size());

        std::vector<double> tscore(nt, -1.0);
        for (size_t i = 0; i < inner_ids.size(); ++i) {
            const uint32_t t = inner_ids[i];
            double w = std::isfinite(winding_vals[i]) ? winding_vals[i] : 0.0;
            const double vis = vis_frac[i];
            if (unoriented_fallback) {
                w = 1.0 - vis;
            } else if (w < -0.55 && vis < 0.05) {
                w = -w;
            }
            double sc = std::clamp(2.0 * (w - 0.5), -1.0, 1.0);
            if (!unoriented_fallback && w < 0.25 && vis > 0.45) {
                sc = std::min(sc, -0.8);
            }
            tscore[t] = sc;
        }

        // 并行内部四面体面片权重计算 + 可控 Gap Closure Size 微缝封堵
        struct InternalFace {
            uint32_t ta;
            uint32_t tb;
            uint32_t a;
            uint32_t b;
            uint32_t c;
        };
        std::vector<InternalFace> ifaces;
        ifaces.reserve(static_cast<size_t>(nt) * 2);
        for (GEO::index_t ta = 0; ta < nt; ++ta) {
            const uint32_t tv[4] = {
                del->cell_vertex(ta, 0), del->cell_vertex(ta, 1),
                del->cell_vertex(ta, 2), del->cell_vertex(ta, 3)
            };
            for (GEO::index_t lf = 0; lf < 4; ++lf) {
                const GEO::index_t tb = del->cell_adjacent(ta, lf);
                if (tb == GEO::NO_INDEX || tb <= ta) continue;
                ifaces.push_back({
                    static_cast<uint32_t>(ta), static_cast<uint32_t>(tb),
                    tv[(lf + 1) & 3], tv[(lf + 2) & 3], tv[(lf + 3) & 3]
                });
            }
        }

        const double lambda_on = 0.02;
        const double lambda_gap_close = 0.04;
        const double lambda_near = 0.15;
        const double lambda_hole = 1.0;
        const double coplanar_tol = 2e-4 * diag;
        const double coplanar_tol2 = coplanar_tol * coplanar_tol;
        const double gap_thresh_norm = (opt.gap_closure_size > 0.0) ? (opt.gap_closure_size * tf.inv_scale) : 0.0;

        std::vector<double> face_area_norm(ifaces.size(), 0.0);
        std::vector<double> face_mult(ifaces.size(), lambda_hole);
        std::vector<double> face_son(ifaces.size(), 0.0);
        std::vector<uint8_t> face_is_barrier(ifaces.size(), 0);  // 1=输入面/共面或已微缝封堵面（泄漏检测屏障）
        std::vector<uint8_t> face_gap_closed(ifaces.size(), 0);
        std::vector<double> face_inradius_norm(ifaces.size(), 0.0);

        if (!ifaces.empty()) {
            GEO::parallel_for(0, static_cast<GEO::index_t>(ifaces.size()), [&](GEO::index_t i) {
                const auto& f = ifaces[i];
                const Vec3& pa = del_res.verts[f.a];
                const Vec3& pb = del_res.verts[f.b];
                const Vec3& pc = del_res.verts[f.c];
                const Vec3 cr = Cross(pb - pa, pc - pa);
                const double flen = Norm(cr);
                const double area = 0.5 * flen;
                const double area_norm = area * inv_d2;
                if (area_norm <= 0.0) return;
                face_area_norm[i] = area_norm;

                const double e0 = Norm(pb - pa);
                const double e1 = Norm(pc - pb);
                const double e2 = Norm(pa - pc);
                const double perim = e0 + e1 + e2;
                const double inradius = (perim > 1e-18) ? (2.0 * area / perim) : 0.0;
                face_inradius_norm[i] = inradius;

                double mult = lambda_hole;
                double son_add = 0.0;
                uint8_t is_bar = 0;

                if (del_res.input_face_map.find(MakeTriKey(f.a, f.b, f.c)) != del_res.input_face_map.end()) {
                    mult = lambda_on;
                    son_add = area_norm;
                    is_bar = 1;
                } else if (!del_res.is_cage[f.a] && !del_res.is_cage[f.b] && !del_res.is_cage[f.c]) {
                    const Vec3 fc = (pa + pb + pc) * (1.0 / 3.0);
                    const Vec3 fn_unit = cr * (1.0 / flen);
                    const GEO::vec3 gp(fc[0], fc[1], fc[2]);
                    GEO::Box qbox;
                    qbox.xyz_min[0] = fc[0] - coplanar_tol;
                    qbox.xyz_min[1] = fc[1] - coplanar_tol;
                    qbox.xyz_min[2] = fc[2] - coplanar_tol;
                    qbox.xyz_max[0] = fc[0] + coplanar_tol;
                    qbox.xyz_max[1] = fc[1] + coplanar_tol;
                    qbox.xyz_max[2] = fc[2] + coplanar_tol;
                    bool hit_coplanar = false;
                    clean_aabb.compute_bbox_facet_bbox_intersections(qbox, [&](GEO::index_t cf) {
                        if (hit_coplanar) return;
                        if (std::abs(Dot(fn_unit, clean_fn[cf])) <= 0.96) return;
                        const double d2 = GEO::Geom::point_triangle_squared_distance(
                            gp,
                            clean_geo.vertices.point(clean_geo.facets.vertex(cf, 0)),
                            clean_geo.vertices.point(clean_geo.facets.vertex(cf, 1)),
                            clean_geo.vertices.point(clean_geo.facets.vertex(cf, 2))
                        );
                        if (d2 <= coplanar_tol2) hit_coplanar = true;
                    });
                    if (hit_coplanar) {
                        mult = lambda_on;
                        son_add = area_norm;
                        is_bar = 1;
                    } else {
                        const double max_e = std::max({e0, e1, e2});
                        const bool protected_contact = (contact_barrier[f.ta] != 0 || contact_barrier[f.tb] != 0);
                        if (gap_thresh_norm > 0.0 && !protected_contact &&
                            2.0 * inradius <= gap_thresh_norm && max_e <= 2.5 * gap_thresh_norm) {
                            // 低于 gap_closure_size 的微缝可控封堵（防粘连屏障优先级更高）
                            mult = lambda_gap_close;
                            son_add = 0.75 * area_norm;
                            face_gap_closed[i] = 1;
                            is_bar = 1;
                        } else {
                            const Vec3 seg = tcent[f.tb] - tcent[f.ta];
                            const Eigen::RowVector3f o(static_cast<float>(tcent[f.ta][0]),
                                                       static_cast<float>(tcent[f.ta][1]),
                                                       static_cast<float>(tcent[f.ta][2]));
                            const Eigen::RowVector3f dir(static_cast<float>(seg[0]),
                                                         static_cast<float>(seg[1]),
                                                         static_cast<float>(seg[2]));
                            igl::Hit<float> hit;
                            if (ei.intersectRay(o, dir, hit, 1e-4f, 1.0f - 1e-4f)) {
                                mult = lambda_near;
                                son_add = 0.5 * area_norm;
                                is_bar = 1;
                            }
                        }
                    }
                }
                face_mult[i] = mult;
                face_son[i] = son_add;
                face_is_barrier[i] = is_bar;
            });
        }

        // 可选：基于种子点的纯微缝最宽瓶颈泄漏路径检测（Widest-Bottleneck Dijkstra）
        const bool run_leak_check = opt.enable_leak_check || (!ext_seed_tets.empty() && !int_seed_tets.empty());
        if (run_leak_check && !int_seed_tets.empty()) {
            std::vector<uint32_t> sources = ext_seed_tets;
            if (sources.empty()) {
                for (GEO::index_t t = 0; t < nt; ++t) {
                    if (is_outer[t]) sources.push_back(static_cast<uint32_t>(t));
                }
            }
            if (!sources.empty()) {
                struct LeakEdge {
                    uint32_t to;
                    double width_norm;
                    uint32_t face_idx;
                };
                std::vector<std::vector<LeakEdge>> leak_adj(nt);
                for (size_t i = 0; i < ifaces.size(); ++i) {
                    if (face_is_barrier[i]) continue;  // 禁止穿越输入壁面或已封堵微缝
                    const double w_norm = 2.0 * face_inradius_norm[i];
                    if (w_norm <= 1e-12) continue;
                    const auto& f = ifaces[i];
                    leak_adj[f.ta].push_back({f.tb, w_norm, static_cast<uint32_t>(i)});
                    leak_adj[f.tb].push_back({f.ta, w_norm, static_cast<uint32_t>(i)});
                }

                std::vector<uint8_t> is_target(nt, 0);
                for (uint32_t t : int_seed_tets) is_target[t] = 1;

                std::vector<double> best_width(nt, -1.0);
                std::vector<uint32_t> parent_tet(nt, UINT32_MAX);
                std::vector<uint32_t> parent_face(nt, UINT32_MAX);

                struct WideNode {
                    double width;
                    uint32_t tet;
                    bool operator<(const WideNode& o) const { return width < o.width; }
                };
                std::priority_queue<WideNode> pq;
                for (uint32_t s : sources) {
                    best_width[s] = std::numeric_limits<double>::infinity();
                    pq.push({best_width[s], s});
                }

                uint32_t reached_target = UINT32_MAX;
                while (!pq.empty()) {
                    const auto cur = pq.top();
                    pq.pop();
                    if (cur.width < best_width[cur.tet]) continue;
                    if (is_target[cur.tet]) {
                        reached_target = cur.tet;
                        break;
                    }
                    for (const auto& e : leak_adj[cur.tet]) {
                        const double cand_w = std::min(cur.width, e.width_norm);
                        if (cand_w > best_width[e.to]) {
                            best_width[e.to] = cand_w;
                            parent_tet[e.to] = cur.tet;
                            parent_face[e.to] = e.face_idx;
                            pq.push({cand_w, e.to});
                        }
                    }
                }

                if (reached_target != UINT32_MAX && std::isfinite(best_width[reached_target])) {
                    res.leak_path.is_detected = true;
                    res.leak_path.bottleneck_width = best_width[reached_target] * tf.scale;
                    std::vector<Vec3> rev_pts;
                    std::set<int32_t> near_patches;
                    uint32_t cur = reached_target;
                    while (cur != UINT32_MAX && rev_pts.size() < 4096) {
                        rev_pts.push_back(tf.ToWorld(tcent[cur]));
                        const uint32_t fi = parent_face[cur];
                        if (fi != UINT32_MAX) {
                            const auto& f = ifaces[fi];
                            const Vec3 fc = (del_res.verts[f.a] + del_res.verts[f.b] + del_res.verts[f.c]) * (1.0 / 3.0);
                            GEO::vec3 gp(fc[0], fc[1], fc[2]), np;
                            double sqd = 0.0;
                            const GEO::index_t nf_idx = clean_aabb.nearest_facet(gp, np, sqd);
                            if (nf_idx != GEO::NO_INDEX && clean.tris[nf_idx].patch_id >= 0) {
                                near_patches.insert(clean.tris[nf_idx].patch_id);
                            }
                        }
                        cur = parent_tet[cur];
                    }
                    std::reverse(rev_pts.begin(), rev_pts.end());
                    res.leak_path.path_step_count = rev_pts.size();
                    res.leak_path.path_points = std::move(rev_pts);
                    res.leak_path.adjacent_patch_ids.assign(near_patches.begin(), near_patches.end());
                }
            }
        }

        // 上界截断 24-bit 量化（来自 DR-1：截断超大远场面积至 100*mean_area，消除 1e9 放大导致的微残余路径爆炸）
        double sum_area = 0.0;
        size_t pos_faces = 0;
        for (size_t i = 0; i < ifaces.size(); ++i) {
            if (face_gap_closed[i]) ++res.gap_closure_face_count;
            if (face_area_norm[i] > 0.0) {
                sum_area += face_area_norm[i];
                ++pos_faces;
            }
        }
        const double mean_area = (pos_faces > 0) ? (sum_area / static_cast<double>(pos_faces)) : 1e-4;
        const double area_cap_upper = 100.0 * mean_area;
        // 将上界面积映射到 2^22 (~4.19e6)，确保反边残余容量恒小于 2^24 且保留 15+ bit 均值面精度
        const double quant_scale = static_cast<double>(1 << 22) / std::max(area_cap_upper, 1e-12);

        MinCutProblem problem;
        problem.node_count = static_cast<int32_t>(nt);
        problem.pinned = std::move(pinned);
        problem.terminal_weight.assign(nt, 0);
        problem.edges.reserve(ifaces.size());

        std::vector<double> s_on(nt, 0.0);
        for (size_t i = 0; i < ifaces.size(); ++i) {
            if (face_area_norm[i] <= 0.0) continue;
            const auto& f = ifaces[i];
            if (face_son[i] > 0.0) {
                s_on[f.ta] += face_son[i];
                s_on[f.tb] += face_son[i];
            }
            const double clamped_a = std::min(face_area_norm[i], area_cap_upper);
            const int32_t cap = std::max<int32_t>(1, static_cast<int32_t>(std::llround(face_mult[i] * clamped_a * quant_scale)));
            problem.edges.push_back({static_cast<int32_t>(f.ta), static_cast<int32_t>(f.tb), cap});
        }
        std::vector<InternalFace>().swap(ifaces);
        std::vector<double>().swap(face_area_norm);
        std::vector<double>().swap(face_mult);
        std::vector<double>().swap(face_son);
        std::vector<uint8_t>().swap(face_is_barrier);
        std::vector<uint8_t>().swap(face_gap_closed);
        std::vector<double>().swap(face_inradius_norm);

        const double beta = 2.0;
        const double gamma = 0.25;
        for (GEO::index_t t = 0; t < nt; ++t) {
            if (problem.pinned[t] != 0) continue;
            const double sc = tscore[t];
            const double vol_norm = tvol[t] * inv_d3;
            const double u = beta * std::abs(sc) * (vol_norm * 10.0 + gamma * s_on[t]);
            const int64_t cap = std::max<int64_t>(1, static_cast<int64_t>(std::llround(u * quant_scale)));
            problem.terminal_weight[t] = (sc > 0.0) ? cap : -cap;
        }
        const auto ts3_2 = std::chrono::steady_clock::now();
        res.timing.stage3_weights_seconds = std::chrono::duration<double>(ts3_2 - ts3_1).count();

        const MinCutSolution mc = SolveMinCut(problem, opt.mincut_solver);
        res.mincut_nodes_total_count = mc.nodes_total_count;
        res.mincut_nodes_contracted_count = mc.nodes_contracted_count;
        res.mincut_nodes_solved_count = mc.nodes_solved_count;

        for (GEO::index_t t = 0; t < nt; ++t) {
            in_tet[t] = (mc.is_source_side[t] && !is_outer[t] && !contact_barrier[t]) ? 1 : 0;
        }
        const auto ts3_3 = std::chrono::steady_clock::now();
        res.timing.stage3_mincut_seconds = std::chrono::duration<double>(ts3_3 - ts3_2).count();
    }

    // === Stage 4 & 5: 增量 2-流形保障 + 世界坐标 float32 自交剥离护栏 ===
    const auto t45_0 = std::chrono::steady_clock::now();
    std::vector<Vec3> world_verts(del_res.verts.size());
    for (size_t i = 0; i < del_res.verts.size(); ++i) {
        world_verts[i] = QuantizeFloat32(tf.ToWorld(del_res.verts[i]));
    }
    const double world_diag = raw_input.bbox_diag;

    TetStarIndex star;
    star.Build(del, del_res.verts, true);
    auto mf = Enforce2ManifoldIncremental(del, star, is_outer, in_tet);
    res.float32_peel_count = AuditAndPeelFloat32SelfIntersections(del, world_verts, star, is_outer, world_diag, in_tet, mf);
    res.manifold_pass_count = mf.passes;
    res.nm_edge_flip_count = mf.nm_edge_flips;
    res.nm_vertex_flip_count = mf.nm_vert_flips;
    const auto t45_1 = std::chrono::steady_clock::now();
    res.timing.stage45_seconds = std::chrono::duration<double>(t45_1 - t45_0).count();

    // === Stage 6a: 提取水密表面与解耦三层持久 patch_id 继承 ===
    const auto t6a_0 = std::chrono::steady_clock::now();
    auto btris = ExtractBoundary(del, world_verts, in_tet);
    if (btris.empty()) {
        return fail_with(StatusCode::TopologyFailure, "empty_output_after_cut", "最小割与流形修复后未留下有效闭合实体。");
    }

    std::unordered_map<uint32_t, uint32_t> out_vmap;
    out_vmap.reserve(btris.size());
    res.output_mesh.tris.resize(btris.size());
    const double proj_tol2 = std::pow(opt.tier2_proj_rel * diag, 2);
    const double strict_hole_tol2 = std::pow(opt.strict_hole_rel * diag, 2);

    for (size_t i = 0; i < btris.size(); ++i) {
        const auto& bt = btris[i];
        uint32_t ov[3];
        for (int k = 0; k < 3; ++k) {
            auto it = out_vmap.find(bt.v[k]);
            if (it == out_vmap.end()) {
                const uint32_t nid = static_cast<uint32_t>(res.output_mesh.verts.size());
                out_vmap[bt.v[k]] = nid;
                res.output_mesh.verts.push_back(world_verts[bt.v[k]]);
                ov[k] = nid;
            } else {
                ov[k] = it->second;
            }
        }
        int32_t out_pid = -1;
        auto itf = del_res.input_face_map.find(MakeTriKey(bt.v[0], bt.v[1], bt.v[2]));
        if (itf != del_res.input_face_map.end() && (!has_input_patch_ids || itf->second >= 0)) {
            out_pid = itf->second;
            ++res.tier1_exact_count;
        } else {
            const Vec3 c_norm = (del_res.verts[bt.v[0]] + del_res.verts[bt.v[1]] + del_res.verts[bt.v[2]]) * (1.0 / 3.0);
            const Vec3 cr = Cross(del_res.verts[bt.v[1]] - del_res.verts[bt.v[0]],
                                  del_res.verts[bt.v[2]] - del_res.verts[bt.v[0]]);
            const double l = Norm(cr);
            const Vec3 on = (l > 1e-18) ? (cr * (1.0 / l)) : Vec3{0.0, 0.0, 1.0};
            const GEO::vec3 gp(c_norm[0], c_norm[1], c_norm[2]);
            GEO::vec3 np;
            double sqd = 0.0;
            const GEO::index_t nf_idx = has_input_patch_ids
                ? clean_aabb.nearest_facet_filtered(gp, np, sqd, [&](GEO::index_t f) { return clean.tris[f].patch_id >= 0; })
                : clean_aabb.nearest_facet(gp, np, sqd);
            const bool is_hole_cap = (nf_idx == GEO::NO_INDEX) || (sqd > strict_hole_tol2);
            if (!is_hole_cap && sqd <= proj_tol2 && std::abs(Dot(on, clean_fn[nf_idx])) > 0.65) {
                out_pid = clean.tris[nf_idx].patch_id;
                ++res.tier2_projected_count;
            } else if (is_hole_cap && sqd <= proj_tol2 && !has_input_patch_ids && std::abs(Dot(on, clean_fn[nf_idx])) > 0.65) {
                out_pid = clean.tris[nf_idx].patch_id;
                ++res.tier2_projected_count;
            } else {
                out_pid = 10000;
                ++res.tier3_cap_count;
            }
        }
        res.output_mesh.tris[i] = {{ov[0], ov[1], ov[2]}, out_pid, 0};
    }
    res.output_mesh.ComputeBounds();

    // === Stage 5.5: 特征与边界锁定的局部重网格润饰与极端狭长面消除 ===
    const auto tp0 = std::chrono::steady_clock::now();
    res.polish = PolishWatertightSurface(res.output_mesh, has_input_patch_ids, opt);
    const auto tp1 = std::chrono::steady_clock::now();
    res.timing.stage55_polish_seconds = std::chrono::duration<double>(tp1 - tp0).count();

    // === Stage 6b: 扁平边拓扑复核 + 补洞连通片聚类 + 质量统计 ===
    const size_t nof = res.output_mesh.tris.size();
    struct OutHalfEdge {
        uint64_t key;
        uint32_t f;
        int8_t dir;
    };
    std::vector<OutHalfEdge> out_he;
    out_he.reserve(nof * 3);
    double total_area = 0.0;
    for (size_t i = 0; i < nof; ++i) {
        const auto& t = res.output_mesh.tris[i];
        const Vec3& p0 = res.output_mesh.verts[t.vertices[0]];
        const Vec3& p1 = res.output_mesh.verts[t.vertices[1]];
        const Vec3& p2 = res.output_mesh.verts[t.vertices[2]];
        res.signed_volume += Dot(p0, Cross(p1, p2)) / 6.0;
        total_area += 0.5 * Norm(Cross(p1 - p0, p2 - p0));
        for (int k = 0; k < 3; ++k) {
            const uint32_t u = t.vertices[k];
            const uint32_t v = t.vertices[(k + 1) % 3];
            out_he.push_back({EdgeKey(u, v), static_cast<uint32_t>(i), (u < v) ? int8_t(1) : int8_t(-1)});
        }
    }
    std::sort(out_he.begin(), out_he.end(), [](const OutHalfEdge& a, const OutHalfEdge& b) {
        if (a.key != b.key) return a.key < b.key;
        return a.f < b.f;
    });

    std::vector<std::array<uint32_t, 3>> f_adj(nof, {UINT32_MAX, UINT32_MAX, UINT32_MAX});
    std::vector<uint8_t> f_adj_cnt(nof, 0);
    for (size_t i = 0; i < out_he.size();) {
        size_t j = i + 1;
        while (j < out_he.size() && out_he[j].key == out_he[i].key) ++j;
        const size_t cnt = j - i;
        if (cnt == 1) {
            ++res.boundary_edge_count;
        } else if (cnt > 2) {
            ++res.non_manifold_edge_count;
        } else {
            if (out_he[i].dir + out_he[i + 1].dir != 0) ++res.same_orientation_edge_count;
            const uint32_t f0 = out_he[i].f;
            const uint32_t f1 = out_he[i + 1].f;
            if (f_adj_cnt[f0] < 3) f_adj[f0][f_adj_cnt[f0]++] = f1;
            if (f_adj_cnt[f1] < 3) f_adj[f1][f_adj_cnt[f1]++] = f0;
        }
        i = j;
    }

    const Vec3 span = {
        std::max(res.output_mesh.bbox_max[0] - res.output_mesh.bbox_min[0], 1e-12),
        std::max(res.output_mesh.bbox_max[1] - res.output_mesh.bbox_min[1], 1e-12),
        std::max(res.output_mesh.bbox_max[2] - res.output_mesh.bbox_min[2], 1e-12)
    };

    std::vector<uint8_t> cap_vis(nof, 0);
    for (size_t i = 0; i < nof; ++i) {
        if (res.output_mesh.tris[i].patch_id < 10000 || cap_vis[i]) continue;
        const int32_t cid = 10000 + static_cast<int32_t>(res.caps.size());
        CapInfo ci;
        ci.cap_id = cid;
        std::set<int32_t> adj_p;
        std::queue<uint32_t> q;
        Vec3 vec_sum{0.0, 0.0, 0.0};
        Vec3 ctr_sum{0.0, 0.0, 0.0};
        cap_vis[i] = 1;
        q.push(static_cast<uint32_t>(i));
        while (!q.empty()) {
            const uint32_t f = q.front();
            q.pop();
            res.output_mesh.tris[f].patch_id = cid;
            ++ci.triangle_count;
            const auto& t = res.output_mesh.tris[f];
            const Vec3& p0 = res.output_mesh.verts[t.vertices[0]];
            const Vec3& p1 = res.output_mesh.verts[t.vertices[1]];
            const Vec3& p2 = res.output_mesh.verts[t.vertices[2]];
            const Vec3 cr = Cross(p1 - p0, p2 - p0) * 0.5;
            const double a = Norm(cr);
            ci.area += a;
            vec_sum = vec_sum + cr;
            ctr_sum = ctr_sum + ((p0 + p1 + p2) * (1.0 / 3.0)) * a;
            for (uint8_t k = 0; k < f_adj_cnt[f]; ++k) {
                const uint32_t nb = f_adj[f][k];
                if (nb == UINT32_MAX || nb == f) continue;
                if (res.output_mesh.tris[nb].patch_id >= 10000) {
                    if (!cap_vis[nb]) {
                        cap_vis[nb] = 1;
                        q.push(nb);
                    }
                } else if (res.output_mesh.tris[nb].patch_id >= 0) {
                    adj_p.insert(res.output_mesh.tris[nb].patch_id);
                }
            }
        }
        ci.area_ratio = (total_area > 1e-12) ? (ci.area / total_area) : 0.0;
        const double vlen = Norm(vec_sum);
        ci.planarity = (ci.area > 1e-12) ? std::min(1.0, vlen / ci.area) : 0.0;
        ci.mean_normal = (vlen > 1e-18) ? (vec_sum * (1.0 / vlen)) : Vec3{0.0, 0.0, 1.0};
        ci.centroid = (ci.area > 1e-12) ? (ctr_sum * (1.0 / ci.area)) : Vec3{0.0, 0.0, 0.0};
        ci.relative_position = {
            (ci.centroid[0] - res.output_mesh.bbox_min[0]) / span[0],
            (ci.centroid[1] - res.output_mesh.bbox_min[1]) / span[1],
            (ci.centroid[2] - res.output_mesh.bbox_min[2]) / span[2]
        };
        ci.adjacent_patch_ids.assign(adj_p.begin(), adj_p.end());
        res.caps.push_back(std::move(ci));
    }

    res.min_angle_deg = res.polish.min_angle_after_deg;
    res.mean_min_angle_deg = res.polish.mean_min_angle_after_deg;
    res.mean_scaled_jacobian = res.polish.mean_scaled_jacobian_after;
    res.output_mesh.ComputeBounds();

    const auto t6 = std::chrono::steady_clock::now();
    res.timing.stage6_seconds = std::chrono::duration<double>((tp0 - t6a_0) + (t6 - tp1)).count();
    res.timing.total_seconds = std::chrono::duration<double>(t6 - t_all0).count();

    if (res.boundary_edge_count > 0 || res.non_manifold_edge_count > 0 ||
        res.same_orientation_edge_count > 0 || res.signed_volume <= 0.0) {
        return fail_with(StatusCode::TopologyFailure, "non_watertight_output", "输出网格未满足闭合 2-流形正向体积不变量。");
    }

    if (res.leak_path.is_detected) {
        res.status = StatusCode::LeakDetected;
        res.status_code = ToStableStatusCode(StatusCode::LeakDetected);
        PushDiagnostic(
            res,
            DiagnosticSeverity::Warning,
            "leak_detected",
            "检测到外域种子与内腔种子之间存在未封堵微缝泄漏路径，建议增大 gap_closure_size 或检查相应面组边界。",
            res.leak_path.path_step_count,
            res.delaunay_tet_count,
            res.leak_path.bottleneck_width,
            "input_unit"
        );
    } else {
        res.status = StatusCode::Ok;
        res.status_code = ToStableStatusCode(StatusCode::Ok);
    }
    return res;
}

}  // 命名空间 detail

}  // 命名空间 scw
