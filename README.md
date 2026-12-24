# SharpCellWrap

SharpCellWrap 是一个基于纯 MIT/BSD/Apache-2.0（文件隔离 MPL-2.0）依赖栈的 C++17 构造式水密表面包裹引擎，用于将任意脏工业 CAD 导出网格与三角面片汤转化为严格零 float32 自交、法向一致朝外的 2-流形水密闭合网格，同时保持尖锐折边、持久边界条件标签与工业仿真出口格式。

## 模块用途

| 能力 | 用途 | 边界 |
| :--- | :--- | :--- |
| 构造式水密包裹核心 | 处理开放破洞、非流形边点、重度自交、共面重叠、法向反转、悬空零厚度薄片与大坐标偏移 | 仅生成闭合表面网格，不生成体网格，不内置桌面 GUI |
| 工业装配体拓扑控制 | 提供空间种子点泄漏路径诊断、`gap_closure_size` 微缝可控封堵与非平行曲面 One-Group / Two-Group 薄壁防粘连 | 防粘连屏障优先级始终高于微缝封堵 |
| 特征与狭长面润饰 | 锁定尖锐 CAD 折边与 `patch_id` 边界，执行翻转、半边塌缩、钝角针面分裂与切向平滑，带 float32 自交原子回滚 | 受 float32 量化精度下限约束，不移动已锁定尖锐边界端点 |
| 物理 AI 与 CFD 出口 | 直接导出 PhysicsNeMo `.vtp`、OpenFOAM 多 solid 命名 ASCII STL、`.fids` 与 `caps.json` 诊断清单 | 核心库零 GPL/AGPL/LGPL/Non-Commercial 依赖；可选 STEP 离散通过独立进程动态链接 OCCT 隔离执行 |
| 零拷贝 Python 绑定 | 通过纯 BSD-3 `nanobind` 提供内存内零拷贝 NumPy 表面包裹与结构化诊断接口 | Windows 下需使用 `Release` 或 `RelWithDebInfo` 构建扩展 |
| 可选 GPU 查询与视觉门控 | 提供纯 Apache-2.0 NVIDIA Warp 可选 GPU 批量绕数/射线/边界投影与 SDF 翻转审计（`sharpcellwrap.gpu_accel`，无 GPU 自动回退 CPU），以及自适应剖切多视角 SoM 与 4 层留存门控 | 核心 C++ 引擎保持纯 CPU 零 CUDA 编译依赖，免费 CPU CI 全绿 |

## 接入方式

| 入口 | 形式 | 头文件或程序 | 链接与部署 |
| :--- | :--- | :--- | :--- |
| 核心 C++ 库 | C++ | `include/scw/core/surface_wrapper.h`、`include/scw/io/mesh_io.h` | CMake 链接 `scw_core`（自动传递 `scw_model` 与 `scw_io`，公开头零三方依赖） |
| 无头命令行 | CLI | `sharpcellwrap` | 单可执行文件运行，Windows 需确保 `embree4.dll` 与 `tbb12.dll` 位于 `PATH` |
| Python 扩展 | Python 脚本 | `python/sharpcellwrap/__init__.py`（`sharpcellwrap._core`） | 启用 `-DSCW_BUILD_PYTHON=ON` 编译后将 `python/` 加入 `PYTHONPATH` |
| 隔离 STEP 工具 | CLI | `tools/step_tess/scw_step_tess` | 可选启用 `-DSCW_BUILD_STEP_TOOL=ON` 独立动态链接 OpenCASCADE |

## 使用示例

一键构建 Release、核心 C++ 扩展、规范门禁审计与 CTest 回归：

```powershell
python "tools/build_sharpcellwrap.py" --config Release --with-python
```

命令行执行带边界标签、种子点泄漏检测与 PhysicsNeMo/OpenFOAM 导出的水密包裹：

```powershell
"build/release/sharpcellwrap" "dirty.stl" "wrapped.stl" --in-faceids "dirty.fids" --patch-names "names.scwmap" --out-faceids "wrapped.fids" --out-caps "caps.json" --out-vtp "wrapped.vtp" --out-openfoam-stl "wrapped_openfoam.stl" --seed-point ext:0,0,2.0 --seed-point int:0,0,0 --leak-check --gap-closure-size 0.05 --deterministic
```

C++ 公开接口最小调用示例：

```cpp
#include "scw/core/surface_wrapper.h"
#include "scw/io/mesh_io.h"

int ExampleWrap(const std::string& input_stl, const std::string& output_stl) {
    scw::SurfaceMesh input;
    std::vector<scw::Diagnostic> diags;
    if (scw::ReadStlMesh(input_stl, input, diags) != scw::StatusCode::Ok) {
        return 1;
    }
    scw::WrapOptions options;
    options.enable_deterministic = true;
    options.gap_closure_size = 0.05;
    const scw::WrapReport report = scw::WrapSurface(input, input.HasExplicitPatchIds(), options);
    if (!report.IsGeometryValid()) {
        return 2;
    }
    return scw::WriteBinaryStl(output_stl, report.output_mesh, diags) == scw::StatusCode::Ok ? 0 : 3;
}
```

Python 零拷贝 NumPy 调用示例：

```python
import numpy as np
import sharpcellwrap

verts = np.ascontiguousarray(vertices_f64, dtype=np.float64)
faces = np.ascontiguousarray(faces_i32, dtype=np.int32)
result = sharpcellwrap.wrap_surface(verts, faces, enable_deterministic=True)
assert result["is_geometry_valid"]
out_verts, out_faces, out_pids = result["vertices"], result["faces"], result["patch_ids"]
```

典型脏工业 CAD 表面包裹前后效果与百万面级加速实证（完整基准指标与更多对比图见 [核心验证说明](docs/modules/core/验证说明.md)）：

![M1_M7 脏工业 CAD 面片汤与水密包裹结果前后对比图](docs/modules/core/assets/m1_m7_sharp_caps_before_after_3d.png)

由 `tools/render_figures.py` 在锁定视角下生成：左图为含 577 条开放边界、643 个自交面与悬空薄片的脏输入，右图为经 SharpCellWrap 包裹后的严格 float32 零自交水密输出（尖锐折边召回 `98.4%`、面组继承准确率 `99.08%`、零薄片泄漏）。

## 调用参数

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `weld_rel` | `double` | `1.5e-5` | 相对包围盒对角线的顶点微焊容差 |
| `feature_angle_deg` | `double` | `25.0` | 尖锐 CAD 折边二面角阈值（度） |
| `gap_closure_size` | `double` | `0.0` | 微缝可控封堵尺寸（输入坐标单位，`<= 0` 关闭） |
| `seed_points` | `std::vector<SeedPoint>` | 空 | 外流场（`ExteriorFluid`）或内腔（`InteriorSolid`）空间种子点 |
| `enable_leak_check` | `bool` | `false` | 开启纯微缝最大瓶颈宽路径泄漏检测 |
| `contact_rules` | `std::vector<ContactPreventionRule>` | 空 | One-Group 或 Two-Group 非平行曲面薄壁防粘连规则 |
| `mincut_solver` | `MinCutSolverKind` | `PersistencyDinic` | 默认采用 24-bit 上界截断量化加精确迭代强持久性图收缩与虚拟端紧凑 12B Dinic，可选 `PersistencyHlpp` 或全图 `DinicCsr` 对照 |
| `enable_polish` | `bool` | `true` | 开启 Stage 5.5 特征与边界锁定润饰及极端狭长面消除 |
| `enable_deterministic` | `bool` | `false` | 锁定单线程与固定随机种子，产出同平台 SHA-256 逐字节一致结果 |

## 输出结果

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `status` / `status_code` | `StatusCode` / `std::string` | 结构化状态码与稳定 `snake_case` 协议码（`ok`、`leak_detected`、`invalid_input` 等） |
| `output_mesh` | `SurfaceMesh` | 闭合 2-流形水密输出表面与继承后的每面 `patch_id` |
| `caps` | `std::vector<CapInfo>` | 补洞连通片的面积、平面度、主法向、相对位置与邻接面组清单 |
| `leak_path` | `LeakPathInfo` | 泄漏检出标记、瓶颈物理宽度、三维折线坐标与涉及面组编号 |
| `polish` | `PolishReport` | 润饰前后最小内角、狭长面计数、Scaled Jacobian 与自交回滚统计 |
| `timing` | `StageTimingSeconds` | 各子阶段墙钟耗时（含 Stage 3 场计算、赋权与最小割细分耗时） |
| `diagnostics` | `std::vector<Diagnostic>` | 结构化诊断条目列表（机器码、分层、受影响计数与中文排障说明） |

## 注意事项

| 约束 | 要求 |
| :--- | :--- |
| 坐标单位 | 接口严格继承输入网格坐标单位（缺省按 mm 解释），不静默缩放 |
| 精确谓词编译选项 | 构建系统强制启用 `/fp:precise`（MSVC）或 `-ffp-contract=off`（GCC/Clang），严禁覆盖开启 FMA 收缩 |
| 许可证与数据红线 | 严禁开启 Geogram `TETGEN`/`TRIANGLE`/`VORPALINE`；严禁向仓库引入私有网格或受限商业权重 |
| 开发文档与规范入口 | 维护实现、测试或文档前请阅读 [通用工程规范](docs/common/README.md)、[核心需求说明](docs/modules/core/需求说明.md)、[核心算法说明](docs/modules/core/算法说明.md) 与 [核心验证说明](docs/modules/core/验证说明.md) |
