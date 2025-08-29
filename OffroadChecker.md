# OffroadChecker 模块

## 概述

OffroadChecker 是 Selfrace 项目中的离路检测模块，用于高效判定车辆是否仍处于道路内。模块采用完全向量化的几何判定与共享空间哈希索引（SpatialHash），在 GPU 上对大批车辆进行批量检测。

## 模块特性

- **GPU 批量化**: 全流程张量化，支持大规模并行检测
- **空间索引**: 通过共享的 `SpatialHash` 构建静态路面索引，仅对候选多边形做精确测试
- **凸四边形半平面测试**: 使用多边形绕序符号与四条边的向量叉乘统一判定点是否在多边形内
- **边界框离散化**: 将车辆边界框离散为若干采样点，提高稳健性

## 核心功能

### 离路检测
- 将车辆边界框（长度、宽度、朝向）离散为若干点
- 使用空间哈希检索候选道路 quad，多边形级别的半平面测试
- 仅当边界框所有采样点均在任一道路多边形内时，视为“在道路上”

### 空间索引
- 基于 `SpatialHash` 的静态索引：以多边形 AABB 作为条目调用 `build_static_index`
- 点查询返回候选 `(point, quad)` 对，大幅减少精确判定的数量

### 批量处理
- 全量 `(N, 5)` 车辆状态一次性处理
- 采用 `scatter_add_` 聚合多多边形命中的点，保证“任意一个多边形包含即为在路内”的一致性

## 主要方法

### 初始化方法

#### `__init__(map_data: RoadNetwork, spatial_hash: SpatialHash, points_per_vehicle_edge: int = 3)`
初始化离路检测器
- **参数**: 
  - `map_data` (RoadNetwork): 含道路 quad 顶点数据与设备属性
  - `spatial_hash` (SpatialHash): 共享空间哈希对象
  - `points_per_vehicle_edge` (int): 车辆每条边的采样点数（≥2），默认 3
- **内部初始化**:
  - `self.device`: 设备
  - `self.road_polygons`: 路面多边形顶点 (Q, 4, 2)
  - 构建静态索引：以多边形 AABB `poly_bounds` 调用 `spatial_hash.build_static_index(poly_bounds)`
  - 预生成单位边界框点模板：`self.local_bbox_points`
  - 预计算凸四边形参数：`_precompute_convex_quad_edges()` → `poly_verts / poly_edges / poly_sign`

### 核心检测方法

#### `check_on_road(states: torch.Tensor) -> torch.Tensor`
批量检测车辆是否在道路上
- **输入**: `states` (N, 5) = `[x, y, heading, length, width]`
- **输出**: `on_road_mask` (N,) bool，True 表示“在道路上”
- **流程**:
  1) `_get_discretized_bounding_boxes`：将单位点模板缩放/旋转/平移到世界坐标 (N, P, 2)
  2) 展平为 (N·P, 2) 并调用 `_batch_point_in_polygon_test`
  3) 将点级别结果还原为 (N, P) 并对每辆车按列 `all()` 聚合

### 辅助方法

#### `_create_local_bbox_points() -> torch.Tensor`
- 生成单位边界框点集模板，范围 [-0.5, 0.5]，包含四条边均匀采样点与中心点

#### `_precompute_convex_quad_edges()`
- 预计算凸四边形参数：
  - `poly_verts` (Q, 4, 2) 顶点
  - `poly_edges` (Q, 4, 2) 顺序边向量 `v_{i+1}-v_i`
  - `poly_sign` (Q,) 顶点绕序符号：CCW=+1，CW=-1（基于多边形有向面积）

#### `_get_discretized_bounding_boxes(states: torch.Tensor) -> torch.Tensor`
- 将单位点模板按 (length, width) 缩放，依据 heading 旋转，再平移到 (x, y)
- 返回 (N, P, 2)

#### `_batch_point_in_polygon_test(points: torch.Tensor) -> torch.Tensor`
- **输入**: `points` (M, 2)
- **输出**: `flat_on_road_mask` (M,) bool
- **算法**:
  1) `candidate_pairs = spatial_hash.query_points(points)` 获取候选 (point_idx, polygon_idx)
  2) 取多边形顶点/边/符号：`poly_verts / poly_edges / poly_sign`
  3) 计算半平面交：`cross = edge × (p - v)`，统一判断 `(sign * cross) >= -eps` 全为 True 则点在多边形内
  4) 使用 `scatter_add_` 将命中写回 `flat_on_road_mask`：同一 `point_idx` 有任意多边形命中即为 True

## 数据结构

- `self.road_polygons`: (Q, 4, 2) 路面 quad 顶点
- `self.local_bbox_points`: (P, 2) 单位边界框点模板
- `self.poly_verts / self.poly_edges / self.poly_sign`: 半平面测试所需参数
- `self.spatial_hash`: 已建立静态索引的空间哈希对象
- `self.points_per_vehicle_edge`: 每条边的采样点数
- `self.device`: 设备

## 算法详解：凸四边形半平面测试

对每条边向量 `e = v_{i+1}-v_i` 与 `d = p - v_i` 做叉乘：`cross = e_x*d_y - e_y*d_x`。
- 逆时针 (CCW) 多边形内：所有 cross ≥ 0；顺时针 (CW) 内：所有 cross ≤ 0。
- 统一写作 `sign * cross ≥ -ε`（`sign` ∈ {+1, -1}），四条边均满足则点在多边形内。

该实现无需射线投射与相交计数，数值上更稳定、且易于向量化。

## 使用示例

```python
import torch
from simulator.offroad import OffroadChecker
from simulator.road import RoadNetwork
from utils.spatial_hash import SpatialHash

device = torch.device('cuda')
road = RoadNetwork('maps/processed_map_Town01_stitched.json', device)
# 构建空间哈希（示例参数）
min_bounds = torch.tensor([-5000.0, -5000.0], device=device)
max_bounds = torch.tensor([ 5000.0,  5000.0], device=device)
spatial_hash = SpatialHash(cell_size=20.0, min_bounds=min_bounds, max_bounds=max_bounds, device=device)

checker = OffroadChecker(road, spatial_hash, points_per_vehicle_edge=3)
# N 辆车的 [x, y, heading, length, width]
states = torch.tensor([[0.0, 0.0, 0.0, 4.5, 2.0]], device=device)
mask = checker.check_on_road(states)
print(mask)
```

## 性能优化

- 所有计算均在 GPU 上进行：大幅提升吞吐
- 静态索引减少精确几何计算次数
- 使用 `scatter_add_` 正确处理“点属于多个多边形”的情况

## 配置参数

- `points_per_vehicle_edge`：增大可提高精度，但会增加采样点与计算量
- 空间哈希参数（网格大小、范围）影响候选集合大小与内存占用

## 相关链接

- [返回主页](Home)
- [RoadNetwork](RoadNetwork)
- [Observation](Observation)
- [Configuration-Guide](Configuration-Guide)
