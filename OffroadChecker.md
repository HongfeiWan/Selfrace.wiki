# OffroadChecker 模块

## 概述

OffroadChecker 是 GIGAFLOW 项目中的离路检测模块，负责高效地检测车辆是否在道路上。该模块使用基于 GPU 加速的批量化算法，结合空间哈希索引来快速判断车辆位置是否在道路边界内。

## 模块特性

- **高性能检测**: 基于GPU加速的批量离路检测
- **精确几何**: 使用射线投射法进行精确的几何判断
- **空间索引**: 集成空间哈希索引提高查询效率
- **批量处理**: 支持大规模车辆的并行检测
- **边界框离散化**: 将车辆边界框离散化为采样点进行检测

## 核心功能

### 离路检测
- 将车辆边界框离散化为多个采样点
- 使用射线投射法判断点是否在道路多边形内
- 只有当所有采样点都在道路内时才认为车辆在道路上

### 空间索引
- 使用空间哈希索引快速定位候选道路多边形
- 减少不必要的几何计算
- 提高大规模场景下的查询效率

### 批量处理
- 支持大规模车辆的并行检测
- 高效的GPU张量操作
- 优化的内存访问模式

## 主要方法

### 初始化方法

#### `__init__(map_data: RoadNetwork, spatial_hash: SpatialHash, points_per_vehicle_edge: int = 3)`
初始化离路检测器
- **参数**: 
  - `map_data` (RoadNetwork) - 包含路面几何信息的RoadNetwork对象
  - `spatial_hash` (SpatialHash) - 预初始化的空间哈希对象
  - `points_per_vehicle_edge` (int) - 沿着车辆边界框每条边采样的点数，默认为3
- **说明**: 初始化检测器，构建静态路面索引，创建本地边界框点模板。使用共享的spatial_hash来提高查询效率

### 核心检测方法

#### `check_on_road(states: torch.Tensor) -> torch.Tensor`
批量检测车辆是否在道路上
- **参数**: `states` (torch.Tensor) - 车辆状态张量，形状为 (N, 5)
  - `[0]`: x - 车辆x坐标
  - `[1]`: y - 车辆y坐标
  - `[2]`: heading - 车辆朝向角度（弧度）
  - `[3]`: length - 车辆长度
  - `[4]`: width - 车辆宽度
- **返回**: `torch.Tensor` - 形状为 (N,) 的布尔张量，True表示车辆在道路上
- **算法流程**:
  1. **边界框离散化**: 将车辆边界框转换为世界坐标系中的采样点
  2. **批量点测试**: 对所有采样点执行"点在多边形内"测试
  3. **整体判断**: 只有当车辆边界框的所有采样点都在道路内时，才认为车辆在道路上

### 辅助方法

#### `_create_local_bbox_points() -> torch.Tensor`
为单位尺寸的边界框创建点模板
- **返回**: `torch.Tensor` - 形状为 (num_points, 2) 的点模板张量
- **说明**: 创建单位尺寸边界框（范围从-0.5到0.5）的点模板，包括边界上的采样点和中心点。这些点将在后续计算中被缩放和旋转到实际的车辆位置

#### `_get_discretized_bounding_boxes(states: torch.Tensor) -> torch.Tensor`
将本地边界框点集根据车辆状态转换到世界坐标系
- **参数**: `states` (torch.Tensor) - 车辆状态张量，形状为 (N, 5)
- **返回**: `torch.Tensor` - 形状为 (N, num_points, 2) 的世界坐标点张量
- **算法说明**:
  1. **缩放**: 根据车辆尺寸缩放点模板
  2. **旋转**: 根据车辆朝向旋转点集
  3. **平移**: 将点集平移到车辆实际位置

#### `_batch_point_in_polygon_test(points: torch.Tensor) -> torch.Tensor`
使用射线投射法执行并行的"点在多边形内"测试
- **参数**: `points` (torch.Tensor) - 待测试的点坐标，形状为 (M, 2)
- **返回**: `torch.Tensor` - 形状为 (M,) 的布尔张量，True表示点在道路内
- **算法说明**:
  1. **空间查询**: 使用空间哈希快速找到候选道路多边形
  2. **射线投射**: 对每个点向任意方向发射射线，统计与多边形边界的交点数
  3. **奇偶判断**: 如果交点数为奇数，则点在多边形内；否则在多边形外

**数学原理**: 基于射线投射定理，从点向任意方向发射射线，统计与多边形边界的交点数。奇数个交点表示点在多边形内部。

## 数据结构

OffroadChecker 模块存储了以下主要变量及其内容：

### 几何信息
- `self.road_polygons` (torch.Tensor): 道路多边形顶点，形状为 (num_polygons, num_vertices, 2)
  - 存储所有道路多边形的顶点坐标
  - 用于射线投射算法的几何计算

- `self.local_bbox_points` (torch.Tensor): 本地边界框点模板，形状为 (num_points, 2)
  - 存储单位尺寸边界框的采样点
  - 包括边界上的采样点和中心点

### 配置参数
- `self.points_per_vehicle_edge` (int): 每条边的采样点数
  - 控制边界框离散化的精度
  - 默认值为3，可根据需要调整

- `self.device` (torch.device): 计算设备
  - 存储张量所在的设备（CPU或GPU）

### 空间索引
- `self.spatial_hash` (SpatialHash): 空间哈希对象
  - 用于快速查询候选道路多边形
  - 提高大规模场景下的查询效率

## 算法详解

### 射线投射算法

射线投射法是判断点是否在多边形内的经典算法：

1. **射线发射**: 从待测试点向任意方向（通常是x轴正方向）发射一条射线
2. **交点统计**: 统计射线与多边形边界的交点数
3. **奇偶判断**: 
   - 奇数个交点：点在多边形内部
   - 偶数个交点：点在多边形外部

### 边界框离散化

为了提高检测精度，将车辆边界框离散化为多个采样点：

1. **模板创建**: 为单位尺寸边界框创建采样点模板
2. **几何变换**: 根据车辆状态进行缩放、旋转和平移
3. **批量检测**: 对所有采样点执行射线投射测试
4. **整体判断**: 只有当所有采样点都在道路内时，才认为车辆在道路上

### 空间索引优化

使用空间哈希索引提高查询效率：

1. **空间划分**: 将地图空间划分为网格
2. **哈希映射**: 将道路多边形映射到相应的网格
3. **快速查询**: 根据车辆位置快速定位候选道路多边形
4. **精确检测**: 只对候选多边形执行射线投射测试

## 使用示例

```python
import torch
from offroad_checker import OffroadChecker
from road_network import RoadNetwork
from spatial_hash import SpatialHash

# 初始化相关组件
device = torch.device('cuda')
road_network = RoadNetwork('path/to/map.json', device)
spatial_hash = SpatialHash(road_network, device)

# 初始化离路检测器
offroad_checker = OffroadChecker(road_network, spatial_hash, points_per_vehicle_edge=3)

# 准备车辆状态数据
num_vehicles = 100
vehicle_states = torch.randn(num_vehicles, 5, device=device)
# vehicle_states: [x, y, heading, length, width]

# 执行离路检测
on_road_mask = offroad_checker.check_on_road(vehicle_states)
# on_road_mask: 布尔张量，True表示车辆在道路上

# 统计结果
num_on_road = on_road_mask.sum().item()
num_off_road = (~on_road_mask).sum().item()
print(f"在道路上: {num_on_road}, 离路: {num_off_road}")
```

## 性能优化

### GPU并行计算
- 所有几何计算都在GPU上进行
- 支持大规模车辆的批量检测
- 高效的张量操作和内存管理

### 空间索引优化
- 使用空间哈希快速定位候选道路多边形
- 减少不必要的几何计算
- 优化内存访问模式

### 算法优化
- 射线投射算法的向量化实现
- 边界框离散化的批量处理
- 高效的布尔运算和掩码操作

## 测试功能

模块包含完整的测试功能，可以独立运行：

**测试功能包括**:
- 地图数据加载和验证
- 随机车辆位置生成
- 多朝向车辆状态测试
- 离路检测结果验证
- Frenet坐标计算
- 地图可视化（包括quads、车辆位置、检测结果等）

**可视化输出**:
- 道路网络地图显示
- 车辆位置和朝向的可视化
- 在道路/离路状态的视觉区分
- Frenet坐标计算结果

## 配置参数

### 采样精度
- `points_per_vehicle_edge`: 控制边界框离散化的精度
- 更高的值提供更精确的检测，但会增加计算开销
- 默认值为3，在精度和性能之间取得平衡

### 空间索引参数
- 网格大小：影响空间哈希的精度和内存使用
- 查询半径：影响候选多边形的数量

## 相关链接

- [返回主页](Home)
- [API参考](API-Reference)
- [配置指南](Configuration-Guide)
- [测试指南](Testing-Guide)
