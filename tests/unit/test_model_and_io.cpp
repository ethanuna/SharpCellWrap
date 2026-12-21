/// @brief 验证 L0 基础数据模型、L1 网格读写与公开 API 边界契约（职责标签：public_contract）。
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "scw/core/surface_wrapper.h"
#include "scw/io/mesh_io.h"
#include "scw/model/diagnostics.h"
#include "scw/model/surface_mesh.h"

namespace {

scw::SurfaceMesh MakeUnitTetrahedron() {
    scw::SurfaceMesh m;
    m.verts = {
        {0.0, 0.0, 0.0},
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0}
    };
    m.tris = {
        {{0, 2, 1}, 0, 0},
        {{0, 1, 3}, 1, 0},
        {{1, 2, 3}, 1, 0},
        {{2, 0, 3}, 2, 0}
    };
    m.ComputeBounds();
    return m;
}

}  // 命名空间

TEST_CASE("PublicContract: EmptyAndInvalidInputsRejectedCleanly", "[public_contract][model]") {
    scw::SurfaceMesh empty;
    const auto rep_empty = scw::WrapSurface(empty, false);
    REQUIRE(rep_empty.status == scw::StatusCode::EmptyMesh);
    REQUIRE(rep_empty.status_code == "empty_mesh");
    REQUIRE(rep_empty.output_mesh.tris.empty());
    REQUIRE(!rep_empty.diagnostics.empty());

    scw::SurfaceMesh bad_nan = MakeUnitTetrahedron();
    bad_nan.verts[0][1] = std::numeric_limits<double>::quiet_NaN();
    const auto rep_nan = scw::WrapSurface(bad_nan, false);
    REQUIRE(rep_nan.status == scw::StatusCode::InvalidInput);
    REQUIRE(rep_nan.output_mesh.tris.empty());

    scw::SurfaceMesh bad_idx = MakeUnitTetrahedron();
    bad_idx.tris[0].vertices[2] = 999;
    const auto rep_idx = scw::WrapSurface(bad_idx, false);
    REQUIRE(rep_idx.status == scw::StatusCode::InvalidInput);

    scw::WrapOptions bad_opt;
    bad_opt.feature_angle_deg = 200.0;
    const auto rep_opt = scw::WrapSurface(MakeUnitTetrahedron(), false, bad_opt);
    REQUIRE(rep_opt.status == scw::StatusCode::InvalidInput);
}

TEST_CASE("PublicContract: BinaryStlVtpAndOpenFoamExportRoundTrip", "[public_contract][io]") {
    const auto mesh = MakeUnitTetrahedron();
    const auto tmp_dir = std::filesystem::temp_directory_path() / "scw_unit_io_test";
    std::filesystem::create_directories(tmp_dir);

    const std::string stl_path = (tmp_dir / "tet.stl").string();
    const std::string vtp_path = (tmp_dir / "tet.vtp").string();
    const std::string of_path = (tmp_dir / "tet_openfoam.stl").string();

    std::vector<scw::Diagnostic> diags;
    REQUIRE(scw::WriteBinaryStl(stl_path, mesh, diags) == scw::StatusCode::Ok);

    scw::SurfaceMesh loaded;
    REQUIRE(scw::ReadStlMesh(stl_path, loaded, diags) == scw::StatusCode::Ok);
    REQUIRE(loaded.verts.size() == 4);
    REQUIRE(loaded.tris.size() == 4);

    REQUIRE(scw::WritePhysicsNeMoVtp(vtp_path, mesh, diags) == scw::StatusCode::Ok);
    {
        std::ifstream in(vtp_path);
        const std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        REQUIRE(content.find("Name=\"patch_id\"") != std::string::npos);
        REQUIRE(content.find("Name=\"is_cap\"") != std::string::npos);
        REQUIRE(content.find("Name=\"cell_area\"") != std::string::npos);
        REQUIRE(content.find("Name=\"cell_normal\"") != std::string::npos);
        REQUIRE(content.find("Name=\"point_normal\"") != std::string::npos);
    }

    const std::map<int32_t, std::string> names = {{0, "inlet"}, {1, "no_slip_wall"}, {2, "outlet"}};
    REQUIRE(scw::WriteOpenFoamMultiSolidStl(of_path, mesh, names, diags) == scw::StatusCode::Ok);
    {
        scw::SurfaceMesh of_loaded;
        std::vector<std::string> solid_names;
        REQUIRE(scw::ReadStlMesh(of_path, of_loaded, diags, &solid_names) == scw::StatusCode::Ok);
        REQUIRE(of_loaded.tris.size() == 4);
        REQUIRE(solid_names.size() == 3);
        REQUIRE(solid_names[0] == "inlet");
        REQUIRE(solid_names[1] == "no_slip_wall");
        REQUIRE(solid_names[2] == "outlet");
    }

    std::filesystem::remove_all(tmp_dir);
}
