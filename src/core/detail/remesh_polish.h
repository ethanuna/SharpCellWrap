/// @brief 声明 Stage 5.5 特征与面组边界保持的局部重网格润饰及狭长面消除内部接口。
#pragma once

#include "scw/core/wrap_options.h"
#include "scw/model/diagnostics.h"
#include "scw/model/surface_mesh.h"

namespace scw {

/// 对水密输出表面执行特征与 patch_id 边界保持的翻转、半边塌缩、钝角狭长面分裂与切向平滑，
/// 并在拓扑与平滑阶段分别执行世界坐标 float32 精确自交审计与原子回滚。
[[nodiscard]] PolishReport PolishWatertightSurface(
    SurfaceMesh& mesh,
    bool has_patch_ids,
    const WrapOptions& options
);

}  // 命名空间 scw
