# ObservationGenerator 模块

## 概述

ObservationGenerator 是 GIGAFLOW 项目中的观测生成模块，负责为批次中的所有智能体生成局部观测。该模块通过完全向量化的操作，一次性为所有环境中的所有智能体高效地计算观测，避免了Python循环，最大限度地利用GPU并行能力。

## 模块特性

- **完全向量化**: 所有操作都基于PyTorch张量，避免Python循环
- **GPU加速**: 充分利用GPU并行计算能力
- **批量处理**: 支持大规模智能体的批量观测生成
- **坐标转换**: 实现世界坐标系到局部坐标系的转换
- **动态维度**: 支持动态计算观测向量维度

## 核心功能

### 观测生成

- 为每个智能体生成局部观测向量
- 包含自身状态、邻居特征、地图信息
- 支持批量化的观测生成

### 邻居检测

- 为每个智能体找到最近的K个邻居
- 完全向量化的邻居检测算法
- 支持视野范围限制

### 坐标转换

- 将世界坐标系下的特征转换到每个智能体的局部坐标系
- 实现旋转和平移变换
- 支持批量化的坐标转换

### 地图特征提取

- 提取附近的车道航点和边界点
- 将地图特征转换到局部坐标系
- 支持可配置的特征数量

## 主要方法

### 初始化方法

#### `__init__(road_network: RoadNetwork, config: Dict, device: torch.device)`

初始化观测生成器

- **参数**: 
  - `road_network` (RoadNetwork) - 道路网络对象，包含地图几何信息
  - `config` (Dict) - 包含观测参数的配置字典
  - `device` (torch.device) - 计算设备 (CPU/GPU)
- **说明**: 从配置中加载观测参数，包括邻居数量、车道数量、边界数量、视野范围等

### 核心生成方法

#### `generate(agents_state: torch.Tensor) -> torch.Tensor`

为所有环境中的所有智能体生成一批观测

- **参数**: `agents_state` (torch.Tensor) - 全局状态张量 (B, M, 7)
  - B: 批次大小 (batch size)
  - M: 智能体数量
  - 7个特征: [x, y, yaw, speed, vehicle_length, vehicle_width, active]
- **返回**: `torch.Tensor` - 展平后的观测向量张量 (B, M, feature_dim)
- **算法流程**:
  1. **获取世界坐标系特征**: 调用 `_get_nearest_neighbors` 和 `_get_nearby_global_points` 获取邻居状态和地图特征
  2. **坐标转换**: 调用 `_world_to_ego_centric` 将所有特征转换到每个智能体的局部坐标系
  3. **展平拼接**: 将局部状态、邻居特征、车道航点和边界点拼接成最终的观测向量

### 邻居检测方法

#### `_get_nearest_neighbors(agents_state: torch.Tensor) -> torch.Tensor`

为每个智能体找到最近的K个邻居，完全向量化版本

- **参数**: `agents_state` (torch.Tensor) - 智能体状态张量 (B, M, 7)
- **返回**: `torch.Tensor` - 邻居状态张量 (B, M, K, 7)
- **算法说明**:
  1. **距离计算**: 使用 `torch.cdist` 计算所有智能体之间的配对距离
  2. **邻居筛选**: 应用多层筛选条件
     - 智能体不能是其自身的邻居 (对角线掩码)
     - 不活跃的智能体不能作为邻居
     - 距离超过视野范围的邻居不考虑
  3. **最近邻居选择**: 使用 `torch.topk` 选择最近的K个邻居
  4. **状态收集**: 使用高级索引高效地收集邻居状态

### 地图特征提取方法

#### `_get_nearby_global_points(agents_state: torch.Tensor, source_points: torch.Tensor, num_points: int) -> torch.Tensor`

为所有智能体从全局点集中找到k个最近的点

- **参数**: 
  - `agents_state` (torch.Tensor) - 智能体状态张量 (B, M, 7)
  - `source_points` (torch.Tensor) - 源点集 (如车道航点或边界点)
  - `num_points` (int) - 需要找到的最近点数量
- **返回**: `torch.Tensor` - 最近点坐标张量 (B, M, num_points, 2)
- **算法说明**:
  1. **距离计算**: 使用 `torch.cdist` 计算智能体位置到所有源点的距离
  2. **最近点选择**: 使用 `torch.topk` 选择最近的num_points个点
  3. **坐标收集**: 收集选中点的坐标

### 坐标转换方法

#### `_world_to_ego_centric(ego_states, neighbor_states, w_lanes_world, w_boundaries_world)`

将世界坐标系下的特征转换到每个智能体的局部坐标系

- **参数**: 
  - `ego_states` (torch.Tensor) - 智能体状态 (B, M, 7)
  - `neighbor_states` (torch.Tensor) - 邻居状态 (B, M, K, 7)
  - `w_lanes_world` (torch.Tensor) - 世界坐标系下的车道航点 (B, M, N_lanes, 2)
  - `w_boundaries_world` (torch.Tensor) - 世界坐标系下的边界点 (B, M, N_boundaries, 2)
- **返回**: `Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]`
  - `local_state`: 局部状态 (B, M, 7) - 包含全局坐标 (x, y, yaw, speed, length, width, active)
  - `neighbors_local`: 局部邻居特征 (B, M, K, 7)
  - `w_lanes_local`: 局部车道航点 (B, M, N_lanes, 2)
  - `w_boundaries_local`: 局部边界点 (B, M, N_boundaries, 2)

### 维度计算方法

#### `get_observation_dim() -> int`

计算观测向量的总维度

- **返回**: `int` - 观测向量的总维度

- **计算方式**:

  ```python
  total_dim = local_state_dim + 
              (num_neighbors * neighbor_feature_dim) + 
              (num_w_lanes * waypoint_feature_dim) + 
              (num_w_boundaries * boundary_feature_dim)
  ```

- **说明**: 动态计算观测维度，支持不同配置下的维度变化

## 数据结构

ObservationGenerator 模块包含以下主要变量及其内容：

### 配置参数

- `self.num_neighbors` (int): 邻居数量，默认为1
- `self.num_w_lanes` (int): 车道航点数量，默认为25
- `self.num_w_boundaries` (int): 边界点数量，默认为26
- `self.horizon` (float): 视野范围，默认为100.0米
- `self.local_state_dim` (int): 局部状态维度，默认为7 (x, y, yaw, speed, length, width, active)
- `self.neighbor_feature_dim` (int): 邻居特征维度，默认为7 (dx, dy, vx, vy, length, width, active)
- `self.waypoint_feature_dim` (int): 航点特征维度，默认为2 (dx, dy)
- `self.boundary_feature_dim` (int): 边界特征维度，默认为2 (dx, dy)

### 对象引用

- `self.road_network` (RoadNetwork): 道路网络对象
- `self.config` (Dict): 配置字典
- `self.device` (torch.device): 计算设备

## 观测向量组成

观测向量包含以下四个主要部分：

### 1. 智能体状态 (agents_state)

**维度**: (B, M, 7)
**内容**: 智能体自身的全局状态信息

- `[0]`: x - 全局x坐标
- `[1]`: y - 全局y坐标
- `[2]`: yaw - 朝向角度（弧度）
- `[3]`: speed - 速度大小
- `[4]`: length - 车辆长度
- `[5]`: width - 车辆宽度
- `[6]`: active - 活跃状态 (0或1)

### 2. 邻居特征 (neighbors)

**维度**: (B, M, K, 7)
**内容**: 附近智能体的相对位置、速度、长度、宽度、活跃状态

- `[0]`: dx - 相对于ego的x方向位置
- `[1]`: dy - 相对于ego的y方向位置
- `[2]`: vx - 相对于ego的x方向速度
- `[3]`: vy - 相对于ego的y方向速度
- `[4]`: length - 邻居车辆长度
- `[5]`: width - 邻居车辆宽度
- `[6]`: active - 邻居活跃状态 (0或1)

### 3. 车道航点 (w_lanes)

**维度**: (B, M, N_lanes, 2)
**内容**: 附近车道航点的相对位置

- `[0]`: dx - 相对于ego的x方向位置
- `[1]`: dy - 相对于ego的y方向位置

### 4. 边界点 (w_boundaries)

**维度**: (B, M, N_boundaries, 2)
**内容**: 附近道路边界点的相对位置

- `[0]`: dx - 相对于ego的x方向位置
- `[1]`: dy - 相对于ego的y方向位置

## 坐标转换系统

### 坐标系定义

- **世界坐标系 (World Coordinate System)**: 全局坐标系，所有智能体和地图元素的绝对位置
- **Ego坐标系 (Ego-centric Coordinate System)**: 以每个智能体为中心的局部坐标系
  - X轴: 智能体前进方向
  - Y轴: 智能体右侧方向

### 坐标转换过程

#### 旋转矩阵构建

```python
# 标准2D旋转矩阵，用于行向量乘法
cos_yaw, sin_yaw = torch.cos(ego_yaw), torch.sin(ego_yaw)
rot_matrix = torch.stack([
    torch.stack([cos_yaw, -sin_yaw], dim=-1), 
    torch.stack([sin_yaw, cos_yaw], dim=-1)
], dim=-2)
```

#### 批量坐标转换

```python
def batch_rotate(points_world, ego_pos, rot_matrix):
    # points_world: (B, M, N, 2), ego_pos: (B, M, 2), rot_matrix: (B, M, 2, 2)
    rel_pos = points_world - ego_pos.unsqueeze(2)
    B, M, N, D = rel_pos.shape
    return torch.bmm(rel_pos.view(B*M, N, D), rot_matrix.view(B*M, D, D)).view(B, M, N, D)
```

#### 邻居状态转换

对于每个邻居智能体，需要转换：

1. **位置转换**: 相对位置从世界坐标转换到ego坐标
2. **速度转换**: 世界坐标系下的速度分量转换到ego坐标系
3. **尺寸转换**: 长度和宽度直接保持原值
4. **活跃状态**: 直接保持布尔值

```python
# 位置转换
rel_pos_neighbors = neighbor_states[..., :2] - ego_pos.unsqueeze(2)
local_pos_neighbors = torch.bmm(
    rel_pos_neighbors.view(B*M, K_neighbors, 2), rot_matrix.view(B*M, 2, 2)
).view(B, M, K_neighbors, 2)

# 速度转换
neighbor_speed = neighbor_states[..., 3]
neighbor_yaw = neighbor_states[..., 2]
vx_world = neighbor_speed * torch.cos(neighbor_yaw)
vy_world = neighbor_speed * torch.sin(neighbor_yaw)
v_world = torch.stack([vx_world, vy_world], dim=-1)
v_local = torch.bmm(
    v_world.view(B*M, K_neighbors, 2), rot_matrix.view(B*M, 2, 2)
).view(B, M, K_neighbors, 2)

# 尺寸和状态
length = neighbor_states[..., 4].unsqueeze(-1)
width = neighbor_states[..., 5].unsqueeze(-1)
active_flag = neighbor_states[..., 6].unsqueeze(-1)
neighbors_local = torch.cat([local_pos_neighbors, v_local, length, width, active_flag], dim=-1)
```

## 动态维度计算

ObservationGenerator 支持动态计算观测维度，通过 `get_observation_dim()` 方法根据当前配置计算总维度：

```python
def get_observation_dim(self) -> int:
    local_state_size = self.local_state_dim  # 局部状态维度
    neighbors_size = self.num_neighbors * self.neighbor_feature_dim  # 邻居特征维度
    w_lanes_size = self.num_w_lanes * self.waypoint_feature_dim  # 车道航点维度
    w_boundaries_size = self.num_w_boundaries * self.boundary_feature_dim  # 边界点维度
    
    total_dim = local_state_size + neighbors_size + w_lanes_size + w_boundaries_size
    return total_dim
```

**优势**:

- **灵活性**: 可以根据配置自动调整网络输入维度
- **一致性**: 确保训练代码和观测生成器使用相同的维度
- **可维护性**: 修改配置时不需要手动更新硬编码的维度值
- **错误预防**: 避免维度不匹配的问题

## 使用示例

```python
import torch
from observation_generator import ObservationGenerator
from road_network import RoadNetwork

# 初始化组件
device = torch.device('cuda')
road_network = RoadNetwork('path/to/map.json', device)
config = {
    'num_neighbors': 5,
    'num_w_lanes': 25,
    'num_w_boundaries': 26,
    'horizon': 100.0
}

# 初始化观测生成器
obs_generator = ObservationGenerator(road_network, config, device)

# 准备输入数据
batch_size, num_agents = 32, 150
agents_state = torch.randn(batch_size, num_agents, 7, device=device)
# agents_state: [x, y, yaw, speed, length, width, active]

# 生成观测
observations = obs_generator.generate(agents_state)
# observations: (batch_size, num_agents, feature_dim)

# 获取观测维度
obs_dim = obs_generator.get_observation_dim()
print(f"观测维度: {obs_dim}")
```

## 性能优化

### GPU并行计算

- 所有计算都在GPU上进行
- 完全向量化的操作，避免Python循环
- 高效的张量操作和内存管理

### 内存优化

- 避免不必要的中间张量创建
- 使用就地操作减少内存占用
- 批量处理减少函数调用开销

### 算法优化

- 使用 `torch.cdist` 进行高效的批量距离计算
- 使用 `torch.topk` 进行高效的最近邻选择
- 使用高级索引进行高效的状态收集

## 测试功能

模块包含完整的测试功能，可以独立运行：

**测试功能包括**:

- 地图数据加载和验证
- 随机车辆位置生成
- 观测生成和验证
- 坐标转换正确性检查
- 邻居检测算法验证
- 地图特征提取测试
- 动态维度计算验证
- 可视化功能（包括车辆绘制、观测可视化等）

**可视化输出**:

- 道路网络地图显示
- 车辆位置和朝向的可视化
- 观测结果的可视化（车道航点、边界点、邻居位置等）
- 邻居车辆的位置、速度和尺寸可视化
- Frenet坐标计算结果
- 观测维度信息输出

## 配置参数

### 观测参数

- `num_neighbors`: 邻居数量，影响观测向量的维度
- `num_w_lanes`: 车道航点数量，影响地图特征维度
- `num_w_boundaries`: 边界点数量，影响边界特征维度
- `horizon`: 视野范围，影响邻居检测的距离阈值

### 性能参数

- 批量大小：影响GPU内存使用和计算效率
- 智能体数量：影响并行计算的规模

## 相关链接

- [返回主页](Home)
- [API参考](API-Reference)
- [配置指南](Configuration-Guide)
- [测试指南](Testing-Guide)