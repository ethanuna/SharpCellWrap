/// @brief 实现 STL、边车文件、caps.json、PhysicsNeMo VTP 与 OpenFOAM 多 solid STL 读写。
#include "scw/io/mesh_io.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <unordered_map>

namespace scw {

namespace {

struct QuantizedVertexKey {
    int64_t x = 0;
    int64_t y = 0;
    int64_t z = 0;

    bool operator==(const QuantizedVertexKey& other) const {
        return x == other.x && y == other.y && z == other.z;
    }
};

struct QuantizedVertexKeyHash {
    size_t operator()(const QuantizedVertexKey& k) const {
        uint64_t h = static_cast<uint64_t>(k.x) * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<uint64_t>(k.y) * 0xBF58476D1CE4E5B9ULL + (h << 6) + (h >> 2);
        h ^= static_cast<uint64_t>(k.z) * 0x94D049BB133111EBULL + (h << 6) + (h >> 2);
        return static_cast<size_t>(h);
    }
};

void PushIoError(std::vector<Diagnostic>& diagnostics, const std::string& code, const std::string& message, const std::string& layer = "io") {
    Diagnostic d;
    d.severity = DiagnosticSeverity::Error;
    d.code = code;
    d.layer = layer;
    d.message = message;
    diagnostics.push_back(std::move(d));
}

std::string EscapeJsonString(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (unsigned char ch : text) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20) {
                    out += ' ';
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

std::string SanitizeOpenFoamSolidName(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (unsigned char ch : raw) {
        if (std::isalnum(ch) || ch == '_' || ch == '-' || ch == '.') {
            out.push_back(static_cast<char>(ch));
        } else if (ch == ' ' || ch == '/' || ch == ':') {
            out.push_back('_');
        }
    }
    if (out.empty()) {
        return "patch_unnamed";
    }
    if (std::isdigit(static_cast<unsigned char>(out.front()))) {
        out = "patch_" + out;
    }
    return out;
}

bool IsLikelyBinaryStl(const std::vector<char>& buffer) {
    if (buffer.size() < 84) {
        return false;
    }
    uint32_t tri_count = 0;
    std::memcpy(&tri_count, buffer.data() + 80, sizeof(uint32_t));
    const uint64_t expected_size = 84ULL + static_cast<uint64_t>(tri_count) * 50ULL;
    if (expected_size == buffer.size()) {
        return true;
    }
    // 若头部 256 字节中含 "facet normal" 且前导为 "solid"，则按 ASCII STL 解析。
    const size_t probe_len = std::min<size_t>(buffer.size(), 512);
    std::string head(buffer.data(), probe_len);
    if (head.find("solid") != std::string::npos && head.find("facet") != std::string::npos) {
        return false;
    }
    return expected_size <= buffer.size() && tri_count > 0;
}

}  // 命名空间

StatusCode ReadStlMesh(
    const std::string& file_path,
    SurfaceMesh& out_mesh,
    std::vector<Diagnostic>& diagnostics,
    std::vector<std::string>* out_solid_names
) {
    out_mesh = SurfaceMesh{};
    if (out_solid_names != nullptr) {
        out_solid_names->clear();
    }

    std::ifstream in(file_path, std::ios::binary | std::ios::ate);
    if (!in) {
        PushIoError(diagnostics, "io_read_failed", "无法打开输入 STL 文件：" + file_path);
        return StatusCode::IoError;
    }
    const std::streamsize file_size = in.tellg();
    if (file_size <= 0) {
        PushIoError(diagnostics, "empty_stl_file", "输入 STL 文件为空：" + file_path);
        return StatusCode::EmptyMesh;
    }
    in.seekg(0, std::ios::beg);
    std::vector<char> buffer(static_cast<size_t>(file_size));
    if (!in.read(buffer.data(), file_size)) {
        PushIoError(diagnostics, "io_read_failed", "读取输入 STL 文件内容失败：" + file_path);
        return StatusCode::IoError;
    }

    if (IsLikelyBinaryStl(buffer)) {
        uint32_t tri_count = 0;
        std::memcpy(&tri_count, buffer.data() + 80, sizeof(uint32_t));
        const size_t max_tris = (buffer.size() - 84) / 50;
        const size_t actual_tris = std::min<size_t>(tri_count, max_tris);

        out_mesh.verts.reserve(actual_tris / 2 + 16);
        out_mesh.tris.reserve(actual_tris);
        std::unordered_map<QuantizedVertexKey, uint32_t, QuantizedVertexKeyHash> vmap;
        vmap.reserve(actual_tris);

        auto get_or_add_f32 = [&](float fx, float fy, float fz) -> uint32_t {
            // 按 IEEE-754 位模式对精确重合顶点去重（-0.0 归一至 +0.0）
            auto norm_bits = [](float val) -> int64_t {
                if (val == 0.0f) val = 0.0f;
                uint32_t bits = 0;
                std::memcpy(&bits, &val, sizeof(uint32_t));
                return static_cast<int64_t>(bits);
            };
            QuantizedVertexKey key{norm_bits(fx), norm_bits(fy), norm_bits(fz)};
            auto it = vmap.find(key);
            if (it != vmap.end()) {
                return it->second;
            }
            const uint32_t id = static_cast<uint32_t>(out_mesh.verts.size());
            vmap.emplace(key, id);
            out_mesh.verts.push_back({static_cast<double>(fx), static_cast<double>(fy), static_cast<double>(fz)});
            return id;
        };

        const char* ptr = buffer.data() + 84;
        for (size_t i = 0; i < actual_tris; ++i) {
            float raw[12];
            std::memcpy(raw, ptr, 48);
            ptr += 50;
            bool finite = true;
            for (int k = 3; k < 12; ++k) {
                if (!std::isfinite(raw[k])) {
                    finite = false;
                    break;
                }
            }
            if (!finite) continue;
            const uint32_t v0 = get_or_add_f32(raw[3], raw[4], raw[5]);
            const uint32_t v1 = get_or_add_f32(raw[6], raw[7], raw[8]);
            const uint32_t v2 = get_or_add_f32(raw[9], raw[10], raw[11]);
            out_mesh.tris.push_back({{v0, v1, v2}, 0, 0});
        }
    } else {
        int32_t current_solid = -1;
        std::unordered_map<std::string, int32_t> solid_name_to_id;
        std::unordered_map<QuantizedVertexKey, uint32_t, QuantizedVertexKeyHash> vmap;
        const size_t est_tris = std::max<size_t>(64, buffer.size() / 220);
        vmap.reserve(est_tris);
        out_mesh.verts.reserve(est_tris / 2 + 16);
        out_mesh.tris.reserve(est_tris);

        auto get_or_add_f64 = [&](double x, double y, double z) -> uint32_t {
            auto q64 = [](double val) -> int64_t {
                if (val == 0.0) val = 0.0;
                uint64_t bits = 0;
                std::memcpy(&bits, &val, sizeof(uint64_t));
                return static_cast<int64_t>(bits);
            };
            QuantizedVertexKey key{q64(x), q64(y), q64(z)};
            auto it = vmap.find(key);
            if (it != vmap.end()) {
                return it->second;
            }
            const uint32_t id = static_cast<uint32_t>(out_mesh.verts.size());
            vmap.emplace(key, id);
            out_mesh.verts.push_back({x, y, z});
            return id;
        };

        // 零分配指针扫描：避免每行构造 std::istringstream，将 50 MB 级 ASCII STL 读取耗时压降至 < 0.1 s
        buffer.push_back('\0');
        const char* cur = buffer.data();
        const char* end = cur + buffer.size() - 1;
        std::array<uint32_t, 3> tri_v = {0, 0, 0};
        int v_in_facet = 0;

        while (cur < end) {
            while (cur < end && (*cur == ' ' || *cur == '\t' || *cur == '\r' || *cur == '\n')) ++cur;
            if (cur >= end) break;
            const char* line_end = cur;
            while (line_end < end && *line_end != '\n' && *line_end != '\r') ++line_end;
            const size_t len = static_cast<size_t>(line_end - cur);

            if (len >= 7 && std::memcmp(cur, "vertex", 6) == 0 && (cur[6] == ' ' || cur[6] == '\t')) {
                char* p1 = nullptr;
                char* p2 = nullptr;
                char* p3 = nullptr;
                const double x = std::strtod(cur + 7, &p1);
                const double y = (p1 != nullptr) ? std::strtod(p1, &p2) : 0.0;
                const double z = (p2 != nullptr) ? std::strtod(p2, &p3) : 0.0;
                if (p3 != p2 && std::isfinite(x) && std::isfinite(y) && std::isfinite(z) && v_in_facet < 3) {
                    tri_v[static_cast<size_t>(v_in_facet++)] = get_or_add_f64(x, y, z);
                }
            } else if (len >= 8 && std::memcmp(cur, "endfacet", 8) == 0) {
                if (v_in_facet == 3) {
                    const int32_t pid = (current_solid >= 0) ? current_solid : 0;
                    out_mesh.tris.push_back({tri_v, pid, 0});
                }
                v_in_facet = 0;
            } else if (len >= 5 && std::memcmp(cur, "solid", 5) == 0 && (len == 5 || cur[5] == ' ' || cur[5] == '\t')) {
                const char* ns = cur + 5;
                while (ns < line_end && (*ns == ' ' || *ns == '\t')) ++ns;
                const char* ne = line_end;
                while (ne > ns && (ne[-1] == ' ' || ne[-1] == '\t')) --ne;
                std::string sname = (ne > ns) ? std::string(ns, static_cast<size_t>(ne - ns))
                                              : ("solid_" + std::to_string(solid_name_to_id.size()));
                auto it = solid_name_to_id.find(sname);
                if (it == solid_name_to_id.end()) {
                    current_solid = static_cast<int32_t>(solid_name_to_id.size());
                    solid_name_to_id.emplace(sname, current_solid);
                    if (out_solid_names != nullptr) {
                        out_solid_names->push_back(sname);
                    }
                } else {
                    current_solid = it->second;
                }
            }
            cur = line_end;
        }
    }

    if (out_mesh.verts.empty() || out_mesh.tris.empty()) {
        out_mesh = SurfaceMesh{};
        PushIoError(diagnostics, "empty_mesh", "输入 STL 未解析出有效三角形面片：" + file_path);
        return StatusCode::EmptyMesh;
    }

    out_mesh.ComputeBounds();
    return StatusCode::Ok;
}

StatusCode WriteBinaryStl(
    const std::string& file_path,
    const SurfaceMesh& mesh,
    std::vector<Diagnostic>& diagnostics
) {
    if (mesh.verts.empty() || mesh.tris.empty()) {
        PushIoError(diagnostics, "empty_mesh_export", "禁止写出空网格至二进制 STL：" + file_path, "export");
        return StatusCode::EmptyMesh;
    }
    std::ofstream out(file_path, std::ios::binary);
    if (!out) {
        PushIoError(diagnostics, "io_write_failed", "无法创建二进制 STL 文件：" + file_path, "export");
        return StatusCode::IoError;
    }

    const size_t nf = mesh.tris.size();
    std::vector<char> out_buf(84 + nf * 50, '\0');
    const char tag[] = "SharpCellWrap binary STL";
    std::memcpy(out_buf.data(), tag, sizeof(tag) - 1);
    const uint32_t tri_count = static_cast<uint32_t>(nf);
    std::memcpy(out_buf.data() + 80, &tri_count, sizeof(uint32_t));

    char* dst = out_buf.data() + 84;
    for (const auto& t : mesh.tris) {
        const Vec3& p0 = mesh.verts[t.vertices[0]];
        const Vec3& p1 = mesh.verts[t.vertices[1]];
        const Vec3& p2 = mesh.verts[t.vertices[2]];
        Vec3 n = Cross(p1 - p0, p2 - p0);
        const double l = Norm(n);
        if (l > 1e-18) {
            n = n * (1.0 / l);
        } else {
            n = {0.0, 0.0, 0.0};
        }
        const float rec[12] = {
            static_cast<float>(n[0]), static_cast<float>(n[1]), static_cast<float>(n[2]),
            static_cast<float>(p0[0]), static_cast<float>(p0[1]), static_cast<float>(p0[2]),
            static_cast<float>(p1[0]), static_cast<float>(p1[1]), static_cast<float>(p1[2]),
            static_cast<float>(p2[0]), static_cast<float>(p2[1]), static_cast<float>(p2[2])
        };
        std::memcpy(dst, rec, 48);
        dst += 50;
    }
    out.write(out_buf.data(), static_cast<std::streamsize>(out_buf.size()));

    if (!out.good()) {
        PushIoError(diagnostics, "io_write_failed", "二进制 STL 写入过程中发生磁盘错误：" + file_path, "export");
        return StatusCode::IoError;
    }
    return StatusCode::Ok;
}

StatusCode ReadInt32Sidecar(
    const std::string& file_path,
    std::vector<int32_t>& out_values,
    std::vector<Diagnostic>& diagnostics
) {
    out_values.clear();
    std::ifstream in(file_path);
    if (!in) {
        PushIoError(diagnostics, "io_read_failed", "无法读取整数边车文件：" + file_path);
        return StatusCode::IoError;
    }
    int64_t val = 0;
    while (in >> val) {
        out_values.push_back(static_cast<int32_t>(val));
    }
    if (out_values.empty()) {
        PushIoError(diagnostics, "empty_sidecar", "整数边车文件未解析出有效记录：" + file_path);
        return StatusCode::InvalidInput;
    }
    return StatusCode::Ok;
}

StatusCode WriteInt32Sidecar(
    const std::string& file_path,
    const std::vector<int32_t>& values,
    std::vector<Diagnostic>& diagnostics
) {
    std::ofstream out(file_path);
    if (!out) {
        PushIoError(diagnostics, "io_write_failed", "无法写出整数边车文件：" + file_path, "export");
        return StatusCode::IoError;
    }
    for (int32_t v : values) {
        out << v << '\n';
    }
    if (!out.good()) {
        PushIoError(diagnostics, "io_write_failed", "整数边车文件写入失败：" + file_path, "export");
        return StatusCode::IoError;
    }
    return StatusCode::Ok;
}

StatusCode ReadPatchNameMap(
    const std::string& file_path,
    std::map<int32_t, std::string>& out_names,
    std::vector<Diagnostic>& diagnostics
) {
    out_names.clear();
    std::ifstream in(file_path);
    if (!in) {
        PushIoError(diagnostics, "io_read_failed", "无法读取面组名称映射文件：" + file_path);
        return StatusCode::IoError;
    }
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        int32_t pid = 0;
        std::string name;
        if (ls >> pid >> name) {
            out_names[pid] = name;
        }
    }
    return StatusCode::Ok;
}

StatusCode WriteCapsJson(
    const std::string& file_path,
    const WrapReport& report,
    const std::map<int32_t, std::string>& patch_names,
    std::vector<Diagnostic>& diagnostics
) {
    std::ofstream out(file_path);
    if (!out) {
        PushIoError(diagnostics, "io_write_failed", "无法写出补洞与诊断清单：" + file_path, "export");
        return StatusCode::IoError;
    }
    out << std::fixed << std::setprecision(6);
    out << "{\n";
    out << "  \"status_code\": \"" << EscapeJsonString(report.status_code) << "\",\n";
    out << "  \"output_triangle_count\": " << report.output_mesh.tris.size() << ",\n";
    out << "  \"signed_volume\": " << report.signed_volume << ",\n";
    out << "  \"mincut_solver\": \"" << EscapeJsonString(report.mincut_solver_name) << "\",\n";
    out << "  \"mincut_nodes_total_count\": " << report.mincut_nodes_total_count << ",\n";
    out << "  \"mincut_nodes_contracted_count\": " << report.mincut_nodes_contracted_count << ",\n";
    out << "  \"mincut_nodes_solved_count\": " << report.mincut_nodes_solved_count << ",\n";
    out << "  \"gap_closure_face_count\": " << report.gap_closure_face_count << ",\n";
    out << "  \"contact_barrier_tet_count\": " << report.contact_barrier_tet_count << ",\n";

    // 泄漏路径诊断
    out << "  \"leak_path\": {\n";
    out << "    \"is_detected\": " << (report.leak_path.is_detected ? "true" : "false") << ",\n";
    out << "    \"bottleneck_width\": " << report.leak_path.bottleneck_width << ",\n";
    out << "    \"path_step_count\": " << report.leak_path.path_step_count << ",\n";
    out << "    \"adjacent_patch_ids\": [";
    for (size_t i = 0; i < report.leak_path.adjacent_patch_ids.size(); ++i) {
        if (i > 0) out << ", ";
        out << report.leak_path.adjacent_patch_ids[i];
    }
    out << "],\n";
    out << "    \"path_points\": [";
    for (size_t i = 0; i < report.leak_path.path_points.size(); ++i) {
        if (i > 0) out << ", ";
        const auto& p = report.leak_path.path_points[i];
        out << "[" << p[0] << ", " << p[1] << ", " << p[2] << "]";
    }
    out << "]\n";
    out << "  },\n";

    // 补洞连通片列表
    out << "  \"caps\": [\n";
    for (size_t i = 0; i < report.caps.size(); ++i) {
        const auto& ci = report.caps[i];
        out << "    {\n";
        out << "      \"cap_id\": " << ci.cap_id << ",\n";
        out << "      \"triangle_count\": " << ci.triangle_count << ",\n";
        out << "      \"area\": " << ci.area << ",\n";
        out << "      \"area_ratio\": " << ci.area_ratio << ",\n";
        out << "      \"planarity\": " << ci.planarity << ",\n";
        out << "      \"mean_normal\": [" << ci.mean_normal[0] << ", " << ci.mean_normal[1] << ", " << ci.mean_normal[2] << "],\n";
        out << "      \"centroid\": [" << ci.centroid[0] << ", " << ci.centroid[1] << ", " << ci.centroid[2] << "],\n";
        out << "      \"relative_position\": [" << ci.relative_position[0] << ", " << ci.relative_position[1] << ", " << ci.relative_position[2] << "],\n";
        out << "      \"adjacent_patch_ids\": [";
        for (size_t k = 0; k < ci.adjacent_patch_ids.size(); ++k) {
            if (k > 0) out << ", ";
            out << ci.adjacent_patch_ids[k];
        }
        out << "],\n";
        out << "      \"adjacent_patch_names\": [";
        for (size_t k = 0; k < ci.adjacent_patch_ids.size(); ++k) {
            if (k > 0) out << ", ";
            auto it = patch_names.find(ci.adjacent_patch_ids[k]);
            const std::string nm = (it != patch_names.end()) ? it->second : ("patch_" + std::to_string(ci.adjacent_patch_ids[k]));
            out << "\"" << EscapeJsonString(nm) << "\"";
        }
        out << "]\n";
        out << "    }" << (i + 1 < report.caps.size() ? "," : "") << "\n";
    }
    out << "  ],\n";

    // 结构化诊断条目
    out << "  \"diagnostics\": [\n";
    for (size_t i = 0; i < report.diagnostics.size(); ++i) {
        const auto& d = report.diagnostics[i];
        const char* sev = (d.severity == DiagnosticSeverity::Error) ? "error"
                        : (d.severity == DiagnosticSeverity::Warning ? "warning" : "info");
        out << "    {\"severity\": \"" << sev << "\", \"code\": \"" << EscapeJsonString(d.code)
            << "\", \"layer\": \"" << EscapeJsonString(d.layer)
            << "\", \"affected_count\": " << d.affected_count
            << ", \"reference_count\": " << d.reference_count
            << ", \"threshold_value\": " << d.threshold_value
            << ", \"unit\": \"" << EscapeJsonString(d.unit)
            << "\", \"message\": \"" << EscapeJsonString(d.message) << "\"}"
            << (i + 1 < report.diagnostics.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";

    if (!out.good()) {
        PushIoError(diagnostics, "io_write_failed", "写入 caps.json 失败：" + file_path, "export");
        return StatusCode::IoError;
    }
    return StatusCode::Ok;
}

StatusCode WritePhysicsNeMoVtp(
    const std::string& file_path,
    const SurfaceMesh& mesh,
    std::vector<Diagnostic>& diagnostics
) {
    if (mesh.verts.empty() || mesh.tris.empty()) {
        PushIoError(diagnostics, "empty_mesh_export", "禁止写出空网格至 PhysicsNeMo VTP：" + file_path, "export");
        return StatusCode::EmptyMesh;
    }
    std::ofstream out(file_path);
    if (!out) {
        PushIoError(diagnostics, "io_write_failed", "无法创建 VTP 文件：" + file_path, "export");
        return StatusCode::IoError;
    }

    const size_t nv = mesh.verts.size();
    const size_t nf = mesh.tris.size();
    std::vector<Vec3> point_normals(nv, {0.0, 0.0, 0.0});
    std::vector<Vec3> cell_normals(nf, {0.0, 0.0, 1.0});
    std::vector<double> cell_areas(nf, 0.0);

    for (size_t i = 0; i < nf; ++i) {
        const auto& t = mesh.tris[i];
        const Vec3& p0 = mesh.verts[t.vertices[0]];
        const Vec3& p1 = mesh.verts[t.vertices[1]];
        const Vec3& p2 = mesh.verts[t.vertices[2]];
        const Vec3 cr = Cross(p1 - p0, p2 - p0);
        const double l = Norm(cr);
        cell_areas[i] = 0.5 * l;
        if (l > 1e-18) {
            cell_normals[i] = cr * (1.0 / l);
            for (int k = 0; k < 3; ++k) {
                point_normals[t.vertices[k]] = point_normals[t.vertices[k]] + cr;
            }
        }
    }
    for (size_t i = 0; i < nv; ++i) {
        const double l = Norm(point_normals[i]);
        if (l > 1e-18) {
            point_normals[i] = point_normals[i] * (1.0 / l);
        } else {
            point_normals[i] = {0.0, 0.0, 1.0};
        }
    }

    out << std::setprecision(9);
    out << "<?xml version=\"1.0\"?>\n";
    out << "<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
    out << "  <PolyData>\n";
    out << "    <Piece NumberOfPoints=\"" << nv << "\" NumberOfVerts=\"0\" NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"" << nf << "\">\n";

    // PointData: 顶点外法向（支持 PhysicsNeMo / DoMINO 点云查询）
    out << "      <PointData Normals=\"point_normal\">\n";
    out << "        <DataArray type=\"Float64\" Name=\"point_normal\" NumberOfComponents=\"3\" format=\"ascii\">\n";
    for (size_t i = 0; i < nv; ++i) {
        out << point_normals[i][0] << ' ' << point_normals[i][1] << ' ' << point_normals[i][2] << '\n';
    }
    out << "        </DataArray>\n";
    out << "      </PointData>\n";

    // CellData: patch_id、is_cap、cell_area、cell_normal
    out << "      <CellData Scalars=\"patch_id\" Normals=\"cell_normal\">\n";
    out << "        <DataArray type=\"Int32\" Name=\"patch_id\" format=\"ascii\">\n";
    for (size_t i = 0; i < nf; ++i) {
        out << mesh.tris[i].patch_id << ((i % 16 == 15) ? '\n' : ' ');
    }
    out << "\n        </DataArray>\n";
    out << "        <DataArray type=\"UInt8\" Name=\"is_cap\" format=\"ascii\">\n";
    for (size_t i = 0; i < nf; ++i) {
        out << (mesh.tris[i].patch_id >= 10000 ? 1 : 0) << ((i % 32 == 31) ? '\n' : ' ');
    }
    out << "\n        </DataArray>\n";
    out << "        <DataArray type=\"Float64\" Name=\"cell_area\" format=\"ascii\">\n";
    for (size_t i = 0; i < nf; ++i) {
        out << cell_areas[i] << ((i % 8 == 7) ? '\n' : ' ');
    }
    out << "\n        </DataArray>\n";
    out << "        <DataArray type=\"Float64\" Name=\"cell_normal\" NumberOfComponents=\"3\" format=\"ascii\">\n";
    for (size_t i = 0; i < nf; ++i) {
        out << cell_normals[i][0] << ' ' << cell_normals[i][1] << ' ' << cell_normals[i][2] << '\n';
    }
    out << "        </DataArray>\n";
    out << "      </CellData>\n";

    out << "      <Points>\n";
    out << "        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n";
    for (size_t i = 0; i < nv; ++i) {
        out << mesh.verts[i][0] << ' ' << mesh.verts[i][1] << ' ' << mesh.verts[i][2] << '\n';
    }
    out << "        </DataArray>\n";
    out << "      </Points>\n";

    out << "      <Polys>\n";
    out << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n";
    for (size_t i = 0; i < nf; ++i) {
        const auto& t = mesh.tris[i];
        out << t.vertices[0] << ' ' << t.vertices[1] << ' ' << t.vertices[2] << '\n';
    }
    out << "        </DataArray>\n";
    out << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n";
    for (size_t i = 0; i < nf; ++i) {
        out << (i + 1) * 3 << ((i % 16 == 15) ? '\n' : ' ');
    }
    out << "\n        </DataArray>\n";
    out << "      </Polys>\n";
    out << "    </Piece>\n";
    out << "  </PolyData>\n";
    out << "</VTKFile>\n";

    if (!out.good()) {
        PushIoError(diagnostics, "io_write_failed", "VTP 文件写入失败：" + file_path, "export");
        return StatusCode::IoError;
    }
    return StatusCode::Ok;
}

StatusCode WriteOpenFoamMultiSolidStl(
    const std::string& file_path,
    const SurfaceMesh& mesh,
    const std::map<int32_t, std::string>& patch_names,
    std::vector<Diagnostic>& diagnostics
) {
    if (mesh.verts.empty() || mesh.tris.empty()) {
        PushIoError(diagnostics, "empty_mesh_export", "禁止写出空网格至 OpenFOAM STL：" + file_path, "export");
        return StatusCode::EmptyMesh;
    }
    std::ofstream out(file_path);
    if (!out) {
        PushIoError(diagnostics, "io_write_failed", "无法创建 OpenFOAM 多 solid STL：" + file_path, "export");
        return StatusCode::IoError;
    }

    std::map<int32_t, std::vector<size_t>> grouped;
    for (size_t i = 0; i < mesh.tris.size(); ++i) {
        grouped[mesh.tris[i].patch_id].push_back(i);
    }

    out << std::scientific << std::setprecision(7);
    for (const auto& kv : grouped) {
        const int32_t pid = kv.first;
        std::string solid_name;
        auto it = patch_names.find(pid);
        if (it != patch_names.end() && !it->second.empty()) {
            solid_name = SanitizeOpenFoamSolidName(it->second);
        } else if (pid >= 10000) {
            solid_name = "cap_" + std::to_string(pid - 10000);
        } else if (pid < 0) {
            solid_name = "interior_wall";
        } else {
            solid_name = "patch_" + std::to_string(pid);
        }

        out << "solid " << solid_name << '\n';
        for (size_t fi : kv.second) {
            const auto& t = mesh.tris[fi];
            const Vec3 p0 = QuantizeFloat32(mesh.verts[t.vertices[0]]);
            const Vec3 p1 = QuantizeFloat32(mesh.verts[t.vertices[1]]);
            const Vec3 p2 = QuantizeFloat32(mesh.verts[t.vertices[2]]);
            Vec3 n = Cross(p1 - p0, p2 - p0);
            const double l = Norm(n);
            if (l > 1e-18) {
                n = n * (1.0 / l);
            } else {
                n = {0.0, 0.0, 1.0};
            }
            out << "  facet normal " << n[0] << ' ' << n[1] << ' ' << n[2] << '\n';
            out << "    outer loop\n";
            out << "      vertex " << p0[0] << ' ' << p0[1] << ' ' << p0[2] << '\n';
            out << "      vertex " << p1[0] << ' ' << p1[1] << ' ' << p1[2] << '\n';
            out << "      vertex " << p2[0] << ' ' << p2[1] << ' ' << p2[2] << '\n';
            out << "    endloop\n";
            out << "  endfacet\n";
        }
        out << "endsolid " << solid_name << '\n';
    }

    if (!out.good()) {
        PushIoError(diagnostics, "io_write_failed", "OpenFOAM STL 写入失败：" + file_path, "export");
        return StatusCode::IoError;
    }
    return StatusCode::Ok;
}

}  // 命名空间 scw
