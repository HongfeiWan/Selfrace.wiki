# RoadNetwork 模块

## 概述

RoadNetwork 是 Selfrace 项目中的道路网络管理模块，负责加载和管理从预处理的 CARLA 地图数据中提取的道路网络。该模块将地图数据（主要是四边形路块 'quads'）加载到 PyTorch 张量中，以便于在 GPU 上进行高效的批量化计算。

## 模块特性

- **高效加载**: 从JSON文件快速加载预处理的地图数据
- **GPU加速**: 所有几何计算都在GPU上进行
- **批量查询**: 支持大规模批量化的道路查询操作
- **Frenet坐标**: 实现完整的Frenet坐标系计算
- **空间索引**: 提供最近道路段的快速查找功能（可选 `SpatialHash` 加速）

## 核心功能

### 地图数据管理
- 加载和解析CARLA地图JSON文件
- 提取道路几何信息（中心线、边界线）
- 管理全局航点数据
- 存储道路元数据

### 几何计算
- 计算道路方向和边界
- 实现Frenet坐标系转换
- 提供点到道路的距离计算
- 支持批量几何查询

### 空间查询
- 最近道路段查找（支持 `SpatialHash` 加速与全流程向量化）
- 航点坐标查询（通过模块暴露的全局张量）
- 批量位置验证
- 高效的空间索引

## 主要方法

### 初始化方法

#### `__init__(map_path: str, device: torch.device)`
初始化道路网络
- **参数**: 
  - `map_path` (str) - 指向预处理后的地图JSON文件的路径
  - `device` (torch.device) - 用于存储地图数据的计算设备
- **说明**: 加载和处理地图数据，计算道路几何信息，存储元数据和全局航点

### 数据加载方法

#### `_load_map_data(map_path: str) -> Dict`
从JSON文件加载地图数据
- **参数**: `map_path` (str) - 地图文件路径
- **返回**: `Dict` - 地图数据字典

#### `_process_map_data(map_data: Dict)`
处理地图数据并转换为PyTorch张量
- **参数**: `map_data` (Dict) - 从JSON加载的地图数据
- **说明**: 提取顶点坐标，计算道路几何信息，存储元数据，加载全局航点

#### `_extract_vertices(quads_data)`
提取顶点坐标
- **参数**: `quads_data` - quads数据列表
- **返回**: 四个顶点张量 (p0, p1, p2, p3)
- **顶点顺序映射**:
  - p0 (left_start) -> vertices[2]
  - p1 (left_end) -> vertices[1] 
  - p2 (right_end) -> vertices[0]
  - p3 (right_start) -> vertices[3]

#### `_compute_road_geometry(vertices)`
计算道路几何信息
- **参数**: `vertices` - 四个顶点张量 (p0, p1, p2, p3)
- **说明**: 计算道路中心线、边界线、方向向量等几何信息

### 查询方法

#### `get_all_lanes_left_boundaries() -> torch.Tensor`
返回所有车道左边界线段
- **返回**: `torch.Tensor` - 形状为 (num_quads, 2, 2) 的张量

#### `get_all_lanes_right_boundaries() -> torch.Tensor`
返回所有车道右边界线段
- **返回**: `torch.Tensor` - 形状为 (num_quads, 2, 2) 的张量

#### `get_all_lanes_centerlines() -> torch.Tensor`
返回地图上所有quad的中心线段
- **返回**: `torch.Tensor` - 形状为 (num_quads, 2, 2) 的张量，代表所有中心线的起点和终点

#### `find_nearest_lanes(points: torch.Tensor, k: int = 1, spatial_hash=None) -> Tuple[torch.Tensor, torch.Tensor]`
为一批输入点找到最近的k个车道(quads)
- **参数**: 
  - `points` (torch.Tensor) - 形状为 (N, 2) 的点坐标张量
  - `k` (int) - 需要为每个点找到的最近车道的数量
  - `spatial_hash` (SpatialHash, optional) - 可选空间哈希对象；若提供，则使用哈希候选并进行全向量化聚合与 `topk` 选择；否则使用暴力搜索
- **返回**: `Tuple[torch.Tensor, torch.Tensor]`
  - `distances`: 形状为 (N, k) 的距离张量
  - `indices`: 形状为 (N, k) 的最近车道(quads)的索引张量
- **说明**:
  - 哈希路径：基于 `spatial_hash.query_points(points)` 获取候选 `(point_idx, quad_idx)`，向量化构建每点候选表并 `topk` 选最近 k 个
  - 无哈希路径：直接对所有 quad 中心点做广播距离计算并 `topk`

### Frenet坐标计算

#### `calculate_frenet_coordinates(vehicle_positions: torch.Tensor, vehicle_headings: torch.Tensor, spatial_hash=None) -> Tuple[torch.Tensor, torch.Tensor]`
计算车辆在Frenet坐标系中的横向距离 d 和角度误差 theta_f
- **参数**: 
  - `vehicle_positions` (torch.Tensor) - 车辆位置，形状为 (B, M, 2) 或 (N, 2)
  - `vehicle_headings` (torch.Tensor) - 车辆朝向角度（弧度），形状为 (B, M) 或 (N,)
  - `spatial_hash` (SpatialHash, optional) - 可选空间哈希对象
- **返回**: `Tuple[torch.Tensor, torch.Tensor]`
  - `d`: 横向距离（带符号）：
    - d > 0 表示车辆在道路左侧
    - d < 0 表示车辆在道路右侧
    - d = 0 表示在道路中心线
  - `theta_f`: 角度误差（弧度）：
    - 正值表示车辆朝向相对道路方向“偏右”（源码以 `atan2(cross, dot)` 计算，方向随实现定义）
    - 负值表示车辆朝向“偏左”

#### 算法说明
1. 为每个车辆找到最近道路段（支持 `SpatialHash` 加速）
2. 计算车辆朝向向量 `[cos(heading), sin(heading)]`
3. 计算横向距离：
   ```
   AP = vehicle_position - road_start
   d = AP × road_direction
   ```
4. 计算角度误差：
   ```
   theta_f = atan2(vehicle_direction × road_direction, vehicle_direction · road_direction)
   ```

## 数据结构

RoadNetwork 模块存储了以下主要变量及其内容：

### 几何信息
- `self.quads_vertices` (torch.Tensor): 所有quads的顶点坐标 (num_quads, 4, 2)
- `self.quad_centerlines` (torch.Tensor): 所有quads的中心线 (num_quads, 2, 2)
- `self.left_boundaries` (torch.Tensor): 所有quads的左边界 (num_quads, 2, 2)
- `self.right_boundaries` (torch.Tensor): 所有quads的右边界 (num_quads, 2, 2)
- `self.quad_directions` (torch.Tensor): 所有quads的方向向量 (num_quads, 2)

### 标识与关联信息
- `self.quad_ids` (torch.Tensor): 每个 quad 的唯一标识 (num_quads,)
- `self.lane_ids` (torch.Tensor): 每个 quad 的车道ID (num_quads,)
- `self.quad_w_lane_ids_assoc` (List): 每个 quad 关联的车道航点ID列表
- `self.quad_w_boundary_ids_assoc` (List): 每个 quad 关联的边界航点ID列表

### 全局航点
- `self.global_w_lane_waypoints` (torch.Tensor): 全局车道航点坐标 (N_lane_pts, 2)
- `self.global_w_boundary_points` (torch.Tensor): 全局边界点坐标 (N_boundary_pts, 2)

### 统计信息
- `self.num_quads` (int): quad 总数
- `self.device` (torch.device): 张量所在设备

## 使用示例

```python
import torch
from simulator.road import RoadNetwork
from utils.spatial_hash import SpatialHash

device = torch.device('cuda')
road_network = RoadNetwork('maps/processed_map_Town01_stitched.json', device)

# 查找最近道路段（带空间哈希加速）
min_bounds = torch.tensor([-5000.0, -5000.0], device=device)
max_bounds = torch.tensor([ 5000.0,  5000.0], device=device)
spatial_hash = SpatialHash(cell_size=5.0, min_bounds=min_bounds, max_bounds=max_bounds, device=device)
quad_min = torch.min(road_network.quad_centerlines, dim=1)[0]
quad_max = torch.max(road_network.quad_centerlines, dim=1)[0]
spatial_hash.build_static_index(torch.stack([quad_min, quad_max], dim=1))

points = torch.randn(100, 2, device=device)
distances, indices = road_network.find_nearest_lanes(points, k=3, spatial_hash=spatial_hash)

# 计算 Frenet 坐标
yaws = torch.rand(100, device=device) * 2 * torch.pi
d, theta_f = road_network.calculate_frenet_coordinates(points, yaws, spatial_hash=spatial_hash)
```

## 测试功能

模块包含完整的测试功能，可以独立运行。

## 性能优化

- GPU 并行计算与广播/向量化操作
- 空间哈希候选聚合 + `topk` 最近邻选择（避免全量暴力搜索）

## 相关链接

- [返回主页](Home)
- [API参考](API-Reference)
- [配置指南](Configuration-Guide)
- [测试指南](Testing-Guide)
