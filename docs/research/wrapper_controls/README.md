# 工业级 Surface Wrapper 拓扑控制与狭长面消除研究

## 研究问题

对标商业工业 CAE/CFD Surface Wrapper（STAR-CCM+、ANSA、HyperMesh、Ansys Fluent FTM）的核心拓扑控制能力，在纯 MIT/BSD 3D 四面体复形包裹引擎中落地种子点泄漏路径诊断、微缝可控封堵、非平行弯曲薄壁防粘连以及含 `patch_id` 约束下的极端狭长面消除。

## 需求对应

| 需求条款 | 课题处理的内容 |
| :--- | :--- |
| [装配体拓扑与泄漏控制](../../modules/core/需求说明.md#req-wrapper-controls) | 提供 `seed_points` 泄漏路径瓶颈宽度诊断、`gap_closure_size` 微缝封堵与曲面 One-Group / Two-Group 薄壁防粘连 |
| [特征保持与狭长面消除](../../modules/core/需求说明.md#req-sliver-polish) | 在保持尖锐折边与命名面组边界严格锁定且 `si = 0` 的前提下压降 `min_ang < 1 deg` 与 `< 5 deg` 狭长面比例 |

## 研究状态

| 状态 | 依据 |
| :--- | :--- |
| 已落地 | 种子点泄漏诊断、微缝可控封堵、非平行弯曲薄壁防粘连与含 `patch_id` 狭长面消除已全部落地并通过 CTest、M1 17 例外部 Oracle 与 M3 门控核验 |

## 资料索引

| 资料 | 说明 |
| :--- | :--- |
| [方案比较](方案比较.md) | 商业 Wrapper 机制与四面体复形纯 MIT 等价方案对比 |
| [实验说明](实验说明.md) | 泄漏诊断、微缝封堵、曲面防粘连与狭长面消融实验声明与结论 |
| [基线说明](基线说明.md) | M1 17 例、T7 狭长面消融、拓扑控制与 M3 留存门控最新实测摘要及配图 |
| [基线数据](基线数据.csv) | M1 17 例公开脏网格逐例实测指标表 |
| [VLM 消融数据](vlm_ablation_data.csv) | 纯 Apache-2.0 开源 VLM（`4B/9B/27B`）与云端参考分层消融明细表 |
