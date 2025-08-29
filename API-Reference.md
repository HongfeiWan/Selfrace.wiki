# API 参考

## 概述

本文档提供了Gigaflow自动驾驶项目中所有核心模块的API参考。每个模块都包含详细的类、方法和参数说明。

## 模块索引

### 核心模块
- [RandomizeComponents](RandomizeComponents) - 随机参数采样模块
- [RoadNetwork](RoadNetwork) - 道路网络管理模块
- [RewardCalculator](RewardCalculator) - 奖励计算模块
- [OffroadChecker](OffroadChecker) - 离路检测模块
- [ObservationGenerator](ObservationGenerator) - 观测生成模块

## 通用数据类型

### 张量形状约定
- `B`: 批次大小 (batch size)
- `M`: 智能体数量 (number of agents)
- `N`: 特征维度 (feature dimension)
- `K`: 邻居数量 (number of neighbors)
- `L`: 车道数量 (number of lanes)
- `P`: 边界点数量 (number of boundary points)

### 设备参数
所有模块都支持以下设备参数：
- `device` (torch.device): 计算设备，可以是 'cpu' 或 'cuda'

### 配置字典
配置字典包含模块的所有参数设置，通常从YAML文件加载。

## 核心类参考

### RandomizeComponents

#### DrivingStyleSampler
```python
class DrivingStyleSampler:
    def __init__(self, device: torch.device = None)
    def sample_mixed_uniform(self, a: float, size: int = 1) -> torch.Tensor
    def sample_driving_style(self, size: int = 1) -> Tuple[torch.Tensor, torch.Tensor]
    def sample_driving_Cacc(self, size: int = 1) -> torch.Tensor
    def sample_driving_Cvel(self, size: int = 1) -> torch.Tensor
    def get_distribution_info(self, a: float) -> Dict
```

#### RewardParameterSampler
```python
class RewardParameterSampler:
    def __init__(self, config: Dict, device: torch.device)
    def sample_all_parameters(self) -> Dict[str, torch.Tensor]
    def sample_delta_goal(self) -> torch.Tensor
    def sample_collision_alpha(self) -> torch.Tensor
    # ... 其他采样方法
```

#### VehicleParameterSampler
```python
class VehicleParameterSampler:
    def __init__(self, config: Dict, device: torch.device)
    def sample_batch_vehicle_parameters(self, batch_size: int) -> Dict[str, torch.Tensor]
    def sample_single_vehicle_parameters(self) -> Dict[str, torch.Tensor]
    def get_vehicle_bounds(self) -> Dict[str, torch.Tensor]
```

### RoadNetwork

```python
class RoadNetwork:
    def __init__(self, map_path: str, device: torch.device)
    def get_all_lanes_left_boundaries(self) -> torch.Tensor
    def get_all_lanes_right_boundaries(self) -> torch.Tensor
    def get_all_lanes_centerlines(self) -> torch.Tensor
    def find_nearest_lanes(self, points: torch.Tensor, k: int = 1) -> Tuple[torch.Tensor, torch.Tensor]
    def get_global_waypoints_by_ids(self, ids: torch.Tensor, point_type: str) -> torch.Tensor
    def calculate_frenet_coordinates(self, vehicle_positions: torch.Tensor, vehicle_headings: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]
```

### RewardCalculator

```python
class RewardCalculator:
    def __init__(self, config: Dict, device: torch.device)
    def calculate(self, agents_state: torch.Tensor, all_collisions: torch.Tensor, offroad_mask: torch.Tensor, dt: float = 0.3, goal_positions: torch.Tensor = None, waypoint_reached: torch.Tensor = None, stop_line_violation: torch.Tensor = None) -> torch.Tensor
    def calculate_goal_reward(self, agent_positions: torch.Tensor, goal_positions: torch.Tensor, speeds: torch.Tensor, waypoint_reached: torch.Tensor) -> torch.Tensor
    def calculate_collision_penalty(self, agents_state: torch.Tensor, all_collisions: torch.Tensor) -> torch.Tensor
    # ... 其他奖励计算方法
    def reset_episode(self)
```

### OffroadChecker

```python
class OffroadChecker:
    def __init__(self, map_data: RoadNetwork, spatial_hash: SpatialHash, points_per_vehicle_edge: int = 3)
    def check_on_road(self, states: torch.Tensor) -> torch.Tensor
    def _create_local_bbox_points(self) -> torch.Tensor
    def _get_discretized_bounding_boxes(self, states: torch.Tensor) -> torch.Tensor
    def _batch_point_in_polygon_test(self, points: torch.Tensor) -> torch.Tensor
```

### ObservationGenerator

```python
class ObservationGenerator:
    def __init__(self, road_network: RoadNetwork, config: Dict, device: torch.device)
    def generate(self, agents_state: torch.Tensor) -> torch.Tensor
    def get_observation_dim(self) -> int
    def _get_nearest_neighbors(self, agents_state: torch.Tensor) -> torch.Tensor
    def _get_nearby_global_points(self, agents_state: torch.Tensor, source_points: torch.Tensor, num_points: int) -> torch.Tensor
    def _world_to_ego_centric(self, ego_states: torch.Tensor, neighbor_states: torch.Tensor, w_lanes_world: torch.Tensor, w_boundaries_world: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
```

## 辅助函数

### 配置加载
```python
def load_config_from_yaml(config_path: str) -> dict:
    """
    从YAML文件加载配置
    
    Args:
        config_path (str): 配置文件路径
        
    Returns:
        dict: 配置字典
    """
```

### 测试函数
每个模块都包含相应的测试函数：
- `test_reward_parameter_sampler()`
- `test_driving_style_sampler()`
- `test_vehicle_parameter_sampler()`
- `test_road_network()`
- `test_offroad_checker()`
- `test_observation_generator()`

## 数据格式

### 智能体状态格式
```python
agents_state: torch.Tensor  # 形状: (B, M, 7)
# [0]: x - 全局x坐标
# [1]: y - 全局y坐标
# [2]: yaw - 朝向角度（弧度）
# [3]: speed - 速度大小
# [4]: length - 车辆长度
# [5]: width - 车辆宽度
# [6]: active - 活跃状态 (0或1)
```

### 车辆状态格式（用于离路检测）
```python
vehicle_states: torch.Tensor  # 形状: (N, 5)
# [0]: x - 车辆x坐标
# [1]: y - 车辆y坐标
# [2]: heading - 车辆朝向角度（弧度）
# [3]: length - 车辆长度
# [4]: width - 车辆宽度
```

### 观测向量格式
```python
observations: torch.Tensor  # 形状: (B, M, feature_dim)
# 包含以下部分：
# - 智能体状态 (7维)
# - 邻居特征 (K * 7维)
# - 车道航点 (L * 2维)
# - 边界点 (P * 2维)
```

## 错误处理

### 常见异常
- `FileNotFoundError`: 配置文件或地图文件不存在
- `ValueError`: 参数值超出有效范围
- `RuntimeError`: GPU内存不足或设备不兼容
- `TypeError`: 输入数据类型不正确

### 错误处理建议
```python
try:
    config = load_config_from_yaml('config.yaml')
    if not config:
        print("警告: 配置文件为空或加载失败")
except FileNotFoundError:
    print("错误: 配置文件不存在")
    config = {}  # 使用默认配置
```

## 性能优化

### GPU使用建议
- 确保所有张量都在同一设备上
- 使用批量操作而不是循环
- 避免频繁的CPU-GPU数据传输

### 内存管理
- 及时释放不需要的张量
- 使用适当的数据类型（float32 vs float64）
- 监控GPU内存使用情况

## 版本兼容性

### PyTorch版本
- 推荐使用 PyTorch 1.8+ 版本
- 支持 CUDA 10.2+ 和 CUDA 11.x

### Python版本
- 支持 Python 3.7+ 版本
- 推荐使用 Python 3.8 或 3.9

## 相关链接

- [返回主页](Home)
- [配置指南](Configuration-Guide)
- [测试指南](Testing-Guide)
- [部署指南](Deployment-Guide)
