# RoadNetwork 模块

## 概述

RoadNetwork 是 GIGAFLOW 项目中的道路网络管理模块，负责加载和管理从预处理的 CARLA 地图数据中提取的道路网络。该模块将地图数据（主要是四边形路块 'quads'）加载到 PyTorch 张量中，以便于在 GPU 上进行高效的批量化计算。

## 模块特性

- **高效加载**: 从JSON文件快速加载预处理的地图数据
- **GPU加速**: 所有几何计算都在GPU上进行
- **批量查询**: 支持大规模批量化的道路查询操作
- **Frenet坐标**: 实现完整的Frenet坐标系计算
- **空间索引**: 提供最近道路段的快速查找功能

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
- 最近道路段查找
- 航点坐标查询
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
- **说明**: 内部函数，负责读取和解析地图JSON文件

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

#### `find_nearest_lanes(points: torch.Tensor, k: int = 1) -> Tuple[torch.Tensor, torch.Tensor]`
为一批输入点找到最近的k个车道(quads)
- **参数**: 
  - `points` (torch.Tensor) - 形状为 (N, 2) 的点坐标张量
  - `k` (int) - 需要为每个点找到的最近车道的数量，默认为1
- **返回**: `Tuple[torch.Tensor, torch.Tensor]`
  - `distances`: 形状为 (N, k) 的距离张量
  - `indices`: 形状为 (N, k) 的最近车道(quads)的索引张量
- **说明**: 使用欧氏距离计算点到车道中心点的距离，返回最近的k个车道

#### `get_global_waypoints_by_ids(ids: torch.Tensor, point_type: str) -> torch.Tensor`
根据ID列表从全局航点库中获取航点坐标
- **参数**: 
  - `ids` (torch.Tensor) - 航点ID列表
  - `point_type` (str) - 点类型 ('w_lane' 或 'w_boundary')
- **返回**: `torch.Tensor` - 航点坐标张量
- **说明**: 支持车道航点和边界航点的查询

### Frenet坐标计算

#### `calculate_frenet_coordinates(vehicle_positions: torch.Tensor, vehicle_headings: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]`
计算车辆在Frenet坐标系中的横向距离d和角度误差theta_f
- **参数**: 
  - `vehicle_positions` (torch.Tensor) - 车辆位置，形状为 (B, M, 2) 或 (N, 2)
  - `vehicle_headings` (torch.Tensor) - 车辆朝向角度（弧度），形状为 (B, M) 或 (N,)
- **返回**: `Tuple[torch.Tensor, torch.Tensor]`
  - `d`: 横向距离，正值表示在道路右侧，负值表示在道路左侧
  - `theta_f`: 角度误差（弧度），正值表示车辆朝向偏左，负值表示偏右

#### 算法说明
1. **找到最近道路段**: 使用 `find_nearest_lanes` 找到距离车辆最近的道路段
2. **计算车辆朝向向量**: 将角度转换为单位向量 `[cos(heading), sin(heading)]`
3. **计算横向距离**: 使用二维叉积计算车辆到道路的垂直距离
   ```
   AP = vehicle_position - road_start
   d = AP × road_direction
   ```
4. **计算角度误差**: 使用 atan2 计算车辆朝向与道路方向的夹角
   ```
   theta_f = atan2(vehicle_direction × road_direction, vehicle_direction · road_direction)
   ```

#### 符号约定
- **d > 0**: 车辆在道路右侧
- **d < 0**: 车辆在道路左侧
- **d = 0**: 车辆在道路中心线上
- **theta_f > 0**: 车辆朝向偏左（需要向右转向）
- **theta_f < 0**: 车辆朝向偏右（需要向左转向）
- **theta_f = 0**: 车辆朝向与道路方向一致

## 数据结构

RoadNetwork 模块存储了以下主要变量及其内容：

### 几何信息
- `self.quads_vertices` (torch.Tensor): 所有quads的顶点坐标 (num_quads, 4, 2)
  - 存储每个quad的四个顶点坐标
  - 顶点顺序: p0 (left_start) -> vertices[2], p1 (left_end) -> vertices[1], p2 (right_end) -> vertices[0], p3 (right_start) -> vertices[3]

- `self.quad_centerlines` (torch.Tensor): 所有quads的中心线 (num_quads, 2, 2)
  - 存储每个quad的中心线起点和终点坐标
  - 用于计算道路方向和Frenet坐标

- `self.left_boundaries` (torch.Tensor): 所有quads的左边界 (num_quads, 2, 2)
  - 存储每个quad的左边界线段起点和终点

- `self.right_boundaries` (torch.Tensor): 所有quads的右边界 (num_quads, 2, 2)
  - 存储每个quad的右边界线段起点和终点

- `self.quad_directions` (torch.Tensor): 所有quads的方向向量 (num_quads, 2)
  - 存储每个quad的归一化方向向量
  - 用于计算Frenet坐标系中的角度误差

### 标识信息
- `self.quad_ids` (torch.Tensor): 所有quads的ID (num_quads,)
  - 存储每个quad的唯一标识符

- `self.lane_ids` (torch.Tensor): 所有quads的车道ID (num_quads,)
  - 存储每个quad所属的车道标识

### 航点信息
- `self.global_w_lane_waypoints` (torch.Tensor): 全局车道航点
  - 存储地图中所有车道航点的坐标
  - 用于路径规划和导航

- `self.global_w_boundary_points` (torch.Tensor): 全局边界航点
  - 存储地图中所有边界航点的坐标
  - 用于边界检测和离路判断

### 关联信息
- `self.quad_w_lane_ids_assoc` (List): 每个quad关联的车道航点ID列表
  - 存储每个quad与车道航点的关联关系
- `self.quad_w_boundary_ids_assoc` (List): 每个quad关联的边界航点ID列表
  - 存储每个quad与边界航点的关联关系

### 统计信息
- `self.num_quads` (int): quads的总数量
  - 记录地图中quad的总数
- `self.device` (torch.device): 计算设备
  - 存储张量所在的设备（CPU或GPU）

## 使用示例

```python
import torch
from road_network import RoadNetwork

# 初始化道路网络
device = torch.device('cuda')
road_network = RoadNetwork('path/to/map.json', device)

# 获取道路几何信息
centerlines = road_network.get_all_lanes_centerlines()
left_boundaries = road_network.get_all_lanes_left_boundaries()
right_boundaries = road_network.get_all_lanes_right_boundaries()

# 查找最近道路段
vehicle_positions = torch.randn(100, 2, device=device)
distances, indices = road_network.find_nearest_lanes(vehicle_positions, k=3)

# 计算Frenet坐标
vehicle_headings = torch.randn(100, device=device) * 2 * torch.pi
d, theta_f = road_network.calculate_frenet_coordinates(vehicle_positions, vehicle_headings)

# 查询航点
waypoint_ids = torch.tensor([1, 2, 3, 4, 5], device=device)
waypoints = road_network.get_global_waypoints_by_ids(waypoint_ids, 'w_lane')
```

## 测试功能

模块包含完整的测试功能，可以独立运行：

```python
if __name__ == '__main__':
    # 测试地图加载和Frenet坐标计算
    # 包括地图可视化、车辆位置生成、Frenet坐标计算等
```

**测试功能包括**:
- 地图数据加载和验证
- 道路几何信息计算
- 最近道路段查找
- Frenet坐标计算
- 地图可视化（包括quads、中心线、车辆位置等）

## 性能优化

### GPU并行计算
- 所有几何计算都在GPU上进行
- 支持批量化的道路查询操作
- 高效的张量操作和内存管理

### 空间索引优化
- 使用最近邻算法快速查找道路段
- 批量化的距离计算
- 优化的内存访问模式

## 相关链接

- [返回主页](Home)
- [API参考](API-Reference)
- [配置指南](Configuration-Guide)
- [测试指南](Testing-Guide)
