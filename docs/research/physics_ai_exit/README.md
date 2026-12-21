# Physics-AI 与 OpenFOAM 导出契约及零拷贝 Python 绑定研究

## 研究问题

对齐 2026 年 NVIDIA PhysicsNeMo（DoMINO / AeroZoo v1.3 / HiLiftAeroML）表面网格字段与单位契约，在 GitHub Actions `ubuntu-latest` 无头 CI 中打通真实 OpenFOAM `surfaceCheck` 与 `snappyHexMesh` + `checkMesh` 校验闭环，并选定跨平台 C++17 零拷贝 NumPy 绑定方案。

## 需求对应

| 需求条款 | 课题处理的内容 |
| :--- | :--- |
| [下游物理仿真与 AI 导出闭环](../../modules/core/需求说明.md#req-downstream-exit) | 导出含完整法向与面积数组的 `.vtp`、多 solid 命名 OpenFOAM STL 与 `bc_manifest.json`，并在 Linux CI 中通过真实 OpenFOAM 校验 |
| [零拷贝 Python 扩展](../../modules/core/需求说明.md#req-python-api) | 基于纯 BSD-3 `nanobind` 提供内存内零拷贝 NumPy 表面包裹接口 |

## 研究状态

| 状态 | 依据 |
| :--- | :--- |
| 已落地 | 6 例工业公开气动与整车套件 `6/6` 通过外部 Oracle 严格水密、命名边界准确率 `99.84%` 至 `100.0%` 及 PhysicsNeMo/OpenFOAM 导出校验，`nanobind` 零拷贝扩展通过全量回归 |

## 资料索引

| 资料 | 说明 |
| :--- | :--- |
| [方案比较](方案比较.md) | VTP 字段契约、OpenFOAM CI 路线与 `nanobind` 对比 `pybind11` |
| [实验说明](实验说明.md) | 工业公开数据集导出与无头 OpenFOAM 校验实验声明与最新结论 |
| [基线说明](基线说明.md) | 6 例气动/整车套件实测指标、隔离 OCCT STEP 与三维着色视觉证据 |
| [基线数据](基线数据.csv) | 6 例工业公开套件逐例实测导出与质量指标表 |
