/// @brief 实现 SurfaceMesh 包围盒计算与面片标签检测。
#include "scw/model/surface_mesh.h"

#include <limits>

namespace scw {

void SurfaceMesh::ComputeBounds() {
    if (verts.empty()) {
        bbox_min = {0.0, 0.0, 0.0};
        bbox_max = {0.0, 0.0, 0.0};
        bbox_diag = 1.0;
        return;
    }
    const double inf = std::numeric_limits<double>::infinity();
    bbox_min = {inf, inf, inf};
    bbox_max = {-inf, -inf, -inf};
    for (const auto& v : verts) {
        for (int axis = 0; axis < 3; ++axis) {
            if (v[axis] < bbox_min[axis]) bbox_min[axis] = v[axis];
            if (v[axis] > bbox_max[axis]) bbox_max[axis] = v[axis];
        }
    }
    const double diag = Norm(bbox_max - bbox_min);
    bbox_diag = (diag > 1e-12) ? diag : 1.0;
}

bool SurfaceMesh::HasExplicitPatchIds() const {
    for (const auto& t : tris) {
        if (t.patch_id != 0) {
            return true;
        }
    }
    return false;
}

}  // 命名空间 scw
