/// @brief 定义网格与工业仿真格式的读写公开契约（不暴露三方库依赖）。
#ifndef SCW_IO_MESH_IO_H_
#define SCW_IO_MESH_IO_H_

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "scw/model/diagnostics.h"
#include "scw/model/surface_mesh.h"

namespace scw {

/// 读取二进制或 ASCII STL 文件。
/// 若为多 solid ASCII STL，自动按 solid 顺序写入 patch_id，并可选填充 out_solid_names。
/// 失败时 out_mesh 保证为空且向 diagnostics 追加一条 layer="io" 的 Error 记录。
[[nodiscard]] StatusCode ReadStlMesh(
    const std::string& file_path,
    SurfaceMesh& out_mesh,
    std::vector<Diagnostic>& diagnostics,
    std::vector<std::string>* out_solid_names = nullptr
);

/// 写出二进制 STL（顶点量化为 float32，面向外法向由顶点右手序决定）。
[[nodiscard]] StatusCode WriteBinaryStl(
    const std::string& file_path,
    const SurfaceMesh& mesh,
    std::vector<Diagnostic>& diagnostics
);

/// 读取每行一个 int32 的边车文件（如 .fids 面片标签或防粘连分组，禁用 .txt 规避终端加密策略）。
[[nodiscard]] StatusCode ReadInt32Sidecar(
    const std::string& file_path,
    std::vector<int32_t>& out_values,
    std::vector<Diagnostic>& diagnostics
);

/// 写出每行一个 int32 的边车文件。
[[nodiscard]] StatusCode WriteInt32Sidecar(
    const std::string& file_path,
    const std::vector<int32_t>& values,
    std::vector<Diagnostic>& diagnostics
);

/// 读取 `patch_id name` 映射文件（.scwmap）。
[[nodiscard]] StatusCode ReadPatchNameMap(
    const std::string& file_path,
    std::map<int32_t, std::string>& out_names,
    std::vector<Diagnostic>& diagnostics
);

/// 写出机器可读的补洞与泄漏诊断清单（caps.json）。
[[nodiscard]] StatusCode WriteCapsJson(
    const std::string& file_path,
    const WrapReport& report,
    const std::map<int32_t, std::string>& patch_names,
    std::vector<Diagnostic>& diagnostics
);

/// 写出兼容 PhysicsNeMo / VTK 的 XML PolyData（.vtp），包含 CellData（patch_id、is_cap、cell_area、cell_normal）
/// 与 PointData（point_normal）。
[[nodiscard]] StatusCode WritePhysicsNeMoVtp(
    const std::string& file_path,
    const SurfaceMesh& mesh,
    std::vector<Diagnostic>& diagnostics
);

/// 写出 OpenFOAM 多 solid 命名 ASCII STL（solid <patch_name> ... endsolid <patch_name>）。
[[nodiscard]] StatusCode WriteOpenFoamMultiSolidStl(
    const std::string& file_path,
    const SurfaceMesh& mesh,
    const std::map<int32_t, std::string>& patch_names,
    std::vector<Diagnostic>& diagnostics
);

}  // 命名空间 scw

#endif  // SCW_IO_MESH_IO_H_
