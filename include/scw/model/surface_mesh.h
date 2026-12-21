/// @brief 定义基础三维几何向量、三角网格容器与无符号边/面键类型。
#ifndef SCW_MODEL_SURFACE_MESH_H_
#define SCW_MODEL_SURFACE_MESH_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace scw {

/// 三维双精度坐标向量，单位继承输入网格（缺省按 mm 解释），与原生 3x double 内存布局严格一致。
struct Vec3 {
    double coords[3] = {0.0, 0.0, 0.0};

    double& operator[](size_t i) { return coords[i]; }
    const double& operator[](size_t i) const { return coords[i]; }
    double* data() { return coords; }
    const double* data() const { return coords; }
    bool operator==(const Vec3& o) const {
        return coords[0] == o.coords[0] && coords[1] == o.coords[1] && coords[2] == o.coords[2];
    }
    bool operator!=(const Vec3& o) const { return !(*this == o); }
};
static_assert(sizeof(Vec3) == 3 * sizeof(double), "Vec3 must remain tightly packed 3x double.");

inline Vec3 operator+(const Vec3& a, const Vec3& b) {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

inline Vec3 operator-(const Vec3& a, const Vec3& b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

inline Vec3 operator*(const Vec3& a, double scalar) {
    return {a[0] * scalar, a[1] * scalar, a[2] * scalar};
}

inline double Dot(const Vec3& a, const Vec3& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline Vec3 Cross(const Vec3& a, const Vec3& b) {
    return {
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    };
}

inline double Norm2(const Vec3& a) {
    return Dot(a, a);
}

inline double Norm(const Vec3& a) {
    return std::sqrt(Norm2(a));
}

/// 将坐标按 IEEE 754 float32 往返量化，用于导出前自交复检。
inline Vec3 QuantizeFloat32(const Vec3& p) {
    return {
        static_cast<double>(static_cast<float>(p[0])),
        static_cast<double>(static_cast<float>(p[1])),
        static_cast<double>(static_cast<float>(p[2]))
    };
}

/// 无向边唯一键，满足 EdgeKey(u, v) == EdgeKey(v, u)。
inline uint64_t EdgeKey(uint32_t u, uint32_t v) {
    if (u > v) {
        std::swap(u, v);
    }
    return (static_cast<uint64_t>(u) << 32) | static_cast<uint64_t>(v);
}

/// 无序三角形顶点三元组键。
struct TriKey {
    uint32_t a = 0;
    uint32_t b = 0;
    uint32_t c = 0;

    bool operator==(const TriKey& other) const {
        return a == other.a && b == other.b && c == other.c;
    }
};

inline TriKey MakeTriKey(uint32_t x, uint32_t y, uint32_t z) {
    if (x > y) std::swap(x, y);
    if (y > z) std::swap(y, z);
    if (x > y) std::swap(x, y);
    return {x, y, z};
}

struct TriKeyHash {
    size_t operator()(const TriKey& k) const {
        uint64_t h = static_cast<uint64_t>(k.a) * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<uint64_t>(k.b) * 0xBF58476D1CE4E5B9ULL + 0x9E3779B9 + (h << 6) + (h >> 2);
        h ^= static_cast<uint64_t>(k.c) * 0x94D049BB133111EBULL + 0x9E3779B9 + (h << 6) + (h >> 2);
        return static_cast<size_t>(h);
    }
};

/// 单个三角形面片及其持久面组标签与防粘连分组标识。
struct Triangle {
    std::array<uint32_t, 3> vertices = {0, 0, 0};
    int32_t patch_id = 0;       ///< 面片边界标签：>=0 原始边界，-1 内部/悬空薄片，>=10000 补洞区域
    int32_t contact_group = 0;  ///< 薄壁防粘连分组编号
};

/// 自持内存的三维三角表面网格容器，所有公开接口不修改只读输入对象。
struct SurfaceMesh {
    std::vector<Vec3> verts;
    std::vector<Triangle> tris;
    Vec3 bbox_min = {0.0, 0.0, 0.0};
    Vec3 bbox_max = {0.0, 0.0, 0.0};
    double bbox_diag = 1.0;

    /// 重新计算轴对齐包围盒与对角线长度（空网格保持默认单位对角线）。
    void ComputeBounds();

    /// 返回当前网格是否携带显式非零或负值面片标签。
    [[nodiscard]] bool HasExplicitPatchIds() const;
};

}  // 命名空间 scw

#endif  // SCW_MODEL_SURFACE_MESH_H_
