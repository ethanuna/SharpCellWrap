/// @brief 验证完整水密包裹管线、确定性复现、种子点泄漏路径、微缝封堵与曲面薄壁防粘连（职责标签：boundary_integration）。
#include <cmath>
#include <cstdint>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "scw/core/surface_wrapper.h"

namespace {

scw::SurfaceMesh MakeSubdividedBox(
    const scw::Vec3& lo,
    const scw::Vec3& hi,
    int divs,
    int32_t contact_group,
    int32_t base_patch_id,
    bool open_top_hole
) {
    scw::SurfaceMesh m;
    auto add_face = [&](int axis, bool is_max, int32_t pid, bool hole) {
        const uint32_t base = static_cast<uint32_t>(m.verts.size());
        const double fixed_v = is_max ? hi[axis] : lo[axis];
        const int a1 = (axis + 1) % 3;
        const int a2 = (axis + 2) % 3;
        for (int i = 0; i <= divs; ++i) {
            for (int j = 0; j <= divs; ++j) {
                const double t1 = static_cast<double>(i) / divs;
                const double t2 = static_cast<double>(j) / divs;
                scw::Vec3 p{0.0, 0.0, 0.0};
                p[axis] = fixed_v;
                p[a1] = lo[a1] + t1 * (hi[a1] - lo[a1]);
                p[a2] = lo[a2] + t2 * (hi[a2] - lo[a2]);
                m.verts.push_back(p);
            }
        }
        for (int i = 0; i < divs; ++i) {
            for (int j = 0; j < divs; ++j) {
                if (hole && i >= divs / 4 && i < divs - divs / 4 && j >= divs / 4 && j < divs - divs / 4) {
                    continue;
                }
                const uint32_t a = base + static_cast<uint32_t>(i * (divs + 1) + j);
                const uint32_t b = base + static_cast<uint32_t>((i + 1) * (divs + 1) + j);
                const uint32_t c = base + static_cast<uint32_t>((i + 1) * (divs + 1) + (j + 1));
                const uint32_t d = base + static_cast<uint32_t>(i * (divs + 1) + (j + 1));
                scw::Vec3 n_out{0.0, 0.0, 0.0};
                n_out[axis] = is_max ? 1.0 : -1.0;
                const scw::Vec3 cr = scw::Cross(m.verts[b] - m.verts[a], m.verts[c] - m.verts[a]);
                if (scw::Dot(cr, n_out) > 0.0) {
                    m.tris.push_back({{a, b, c}, pid, contact_group});
                    m.tris.push_back({{a, c, d}, pid, contact_group});
                } else {
                    m.tris.push_back({{a, c, b}, pid, contact_group});
                    m.tris.push_back({{a, d, c}, pid, contact_group});
                }
            }
        }
    };
    add_face(0, false, base_patch_id + 0, false);
    add_face(0, true, base_patch_id + 1, false);
    add_face(1, false, base_patch_id + 2, false);
    add_face(1, true, base_patch_id + 3, false);
    add_face(2, false, base_patch_id + 4, false);
    add_face(2, true, base_patch_id + 5, open_top_hole);
    m.ComputeBounds();
    return m;
}

void AppendMesh(scw::SurfaceMesh& dst, const scw::SurfaceMesh& src) {
    const uint32_t voff = static_cast<uint32_t>(dst.verts.size());
    dst.verts.insert(dst.verts.end(), src.verts.begin(), src.verts.end());
    for (auto t : src.tris) {
        t.vertices[0] += voff;
        t.vertices[1] += voff;
        t.vertices[2] += voff;
        dst.tris.push_back(t);
    }
    dst.ComputeBounds();
}

}  // 命名空间

TEST_CASE("Pipeline: DeterministicRepeatabilityAndLargeOffset", "[boundary_integration][core]") {
    const auto box = MakeSubdividedBox({1e5, -2e5, 5e4}, {1e5 + 1.0, -2e5 + 1.0, 5e4 + 1.0}, 4, 0, 0, true);
    scw::WrapOptions opt;
    opt.enable_deterministic = true;

    const auto r1 = scw::WrapSurface(box, true, opt);
    const auto r2 = scw::WrapSurface(box, true, opt);

    REQUIRE(r1.IsGeometryValid());
    REQUIRE(r2.IsGeometryValid());
    REQUIRE(r1.output_mesh.verts.size() == r2.output_mesh.verts.size());
    REQUIRE(r1.output_mesh.tris.size() == r2.output_mesh.tris.size());
    for (size_t i = 0; i < r1.output_mesh.verts.size(); ++i) {
        REQUIRE(r1.output_mesh.verts[i] == r2.output_mesh.verts[i]);
    }
    for (size_t i = 0; i < r1.output_mesh.tris.size(); ++i) {
        REQUIRE(r1.output_mesh.tris[i].vertices == r2.output_mesh.tris[i].vertices);
        REQUIRE(r1.output_mesh.tris[i].patch_id == r2.output_mesh.tris[i].patch_id);
    }
    REQUIRE(std::abs(r1.signed_volume - 1.0) < 0.05);
    REQUIRE(r1.caps.size() >= 1);
}

TEST_CASE("Pipeline: SeedPointLeakDetectionAndGapClosureSealing", "[boundary_integration][leak]") {
    // 构造顶面带 0.5x0.5 开口的单位立方体
    const auto box = MakeSubdividedBox({-0.5, -0.5, -0.5}, {0.5, 0.5, 0.5}, 4, 0, 0, true);

    scw::WrapOptions opt_leak;
    opt_leak.enable_deterministic = true;
    opt_leak.enable_leak_check = true;
    opt_leak.seed_points = {
        {{0.0, 0.0, 0.9}, scw::SeedPointRole::ExteriorFluid},
        {{0.0, 0.0, 0.0}, scw::SeedPointRole::InteriorSolid}
    };
    const auto r_leak = scw::WrapSurface(box, true, opt_leak);
    REQUIRE(r_leak.IsGeometryValid());
    REQUIRE(r_leak.status == scw::StatusCode::LeakDetected);
    REQUIRE(r_leak.leak_path.is_detected);
    REQUIRE(r_leak.leak_path.bottleneck_width > 0.05);
    REQUIRE(r_leak.leak_path.path_points.size() >= 2);

    // 启用大于开口瓶颈的 gap_closure_size 后，微缝应被稳定封堵且无泄漏报告
    scw::WrapOptions opt_close = opt_leak;
    opt_close.gap_closure_size = r_leak.leak_path.bottleneck_width * 2.5;
    const auto r_closed = scw::WrapSurface(box, true, opt_close);
    REQUIRE(r_closed.IsGeometryValid());
    REQUIRE(r_closed.gap_closure_face_count > 0);
    REQUIRE(!r_closed.leak_path.is_detected);
    REQUIRE(r_closed.status == scw::StatusCode::Ok);
}

TEST_CASE("Pipeline: CurvedTwoGroupContactPreventionKeepsNarrowSlotOpen", "[boundary_integration][contact]") {
    // 构造两个存在 0.04 窄缝且略带倾角的薄壁板（测试非平行双组防粘连）
    auto plate_a = MakeSubdividedBox({0.0, 0.0, 0.0}, {1.0, 1.0, 0.12}, 6, 1, 10, false);
    auto plate_b = MakeSubdividedBox({0.0, 0.0, 0.16}, {1.0, 1.0, 0.28}, 6, 2, 20, false);
    // 给 plate_b 施加轻微弯曲弓形，验证非平行曲面薄壁防粘连
    for (auto& v : plate_b.verts) {
        v[2] += 0.03 * std::sin(v[0] * 3.14159265);
    }
    scw::SurfaceMesh assembly;
    AppendMesh(assembly, plate_a);
    AppendMesh(assembly, plate_b);

    scw::WrapOptions opt;
    opt.enable_deterministic = true;
    scw::ContactPreventionRule rule;
    rule.mode = scw::ContactPreventionMode::TwoGroup;
    rule.group_a = 1;
    rule.group_b = 2;
    rule.gap_tolerance_rel = 0.08;
    opt.contact_rules.push_back(rule);

    const auto rep = scw::WrapSurface(assembly, true, opt);
    REQUIRE(rep.IsGeometryValid());
    REQUIRE(rep.contact_barrier_tet_count > 0);
    // 若两薄板未粘连，总体积应接近两板真实体积之和 0.24（若错误桥接粘连会膨胀至 ~0.29+）
    REQUIRE(rep.signed_volume < 0.265);
    REQUIRE(rep.signed_volume > 0.215);
}
