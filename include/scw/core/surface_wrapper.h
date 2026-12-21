/// @brief 声明 SharpCellWrap 核心水密表面包裹公开 C++17 接口。
#ifndef SCW_CORE_SURFACE_WRAPPER_H_
#define SCW_CORE_SURFACE_WRAPPER_H_

#include "scw/core/wrap_options.h"
#include "scw/model/diagnostics.h"
#include "scw/model/surface_mesh.h"

namespace scw {

/// 初始化底层几何计算运行时（幂等、线程安全，WrapSurface 内部也会按需自动调用）。
void InitializeRuntime();

/// 将任意脏三角网格或带边界标签的 CAD 导出表面构造成严格零 float32 自交、
/// 法向一致朝外的 2-流形水密闭合网格。
///
/// 契约说明：
/// 1. 单位约定：输入网格坐标单位原样继承至输出网格，接口不静默缩放单位。
/// 2. 只读输入：input_mesh 为只读引用，调用过程中不会被修改；输出网格自持独立内存。
/// 3. 线程安全：支持多线程并发调用（内部对 Geogram 顶层 Delaunay 加互斥锁保护）；
///    当 options.enable_deterministic == true 时，调用过程全局串行化并锁定单线程与固定种子，
///    保证同平台、同构建下重复运行输出逐字节 SHA-256 一致。
/// 4. 错误隔离：参数非法或输入为空时返回 StatusCode::InvalidInput / StatusCode::EmptyMesh，
///    且 report.output_mesh 保证为空；检测到未封堵泄漏时在保留有效水密网格的同时将
///    status 置为 StatusCode::LeakDetected 并填充 report.leak_path。
[[nodiscard]] WrapReport WrapSurface(
    const SurfaceMesh& input_mesh,
    bool has_input_patch_ids,
    const WrapOptions& options = {}
);

}  // 命名空间 scw

#endif  // SCW_CORE_SURFACE_WRAPPER_H_
