# 配置指南

## 概述

本文档详细介绍了Gigaflow自动驾驶项目的配置系统，包括配置文件格式、参数说明和最佳实践。

## 配置文件格式

项目使用YAML格式的配置文件，支持层次化的参数组织。配置文件通常包含以下主要部分：

```yaml
# 车辆动力学参数
dynamics:
  vehicle_length_min: 3.0
  vehicle_length_max: 5.0
  vehicle_width_min: 1.5
  vehicle_width_max: 2.5

# 奖励函数参数
reward:
  delta_goal_min: 2.0
  delta_goal_max: 5.0
  collision_alpha_min: 0.5
  collision_alpha_max: 2.0
  # ... 其他奖励参数

# 观测生成参数
observation:
  num_neighbors: 5
  num_w_lanes: 25
  num_w_boundaries: 26
  horizon: 100.0

# 仿真参数
simulation:
  dt: 0.3
  max_steps: 1000
  batch_size: 32
  num_agents: 150
```

## 参数详解

### 车辆动力学参数 (dynamics)

#### 车辆尺寸参数
```yaml
dynamics:
  vehicle_length_min: 3.0    # 车辆长度最小值 (米)
  vehicle_length_max: 5.0    # 车辆长度最大值 (米)
  vehicle_width_min: 1.5     # 车辆宽度最小值 (米)
  vehicle_width_max: 2.5     # 车辆宽度最大值 (米)
```

**说明**: 这些参数控制随机生成的车辆尺寸范围。车辆长度和宽度都会从指定范围内均匀采样。

**建议值**:
- 小型车: length [3.0, 4.0], width [1.5, 1.8]
- 中型车: length [4.0, 5.0], width [1.8, 2.2]
- 大型车: length [5.0, 6.0], width [2.2, 2.5]

### 奖励函数参数 (reward)

#### 目标奖励参数
```yaml
reward:
  delta_goal_min: 2.0        # 目标距离阈值最小值 (米)
  delta_goal_max: 5.0        # 目标距离阈值最大值 (米)
  goal_speed: 2.5            # 目标速度 (米/秒)
  goal_reward: 1.0           # 目标达成奖励值
```

#### 安全惩罚参数
```yaml
reward:
  collision_alpha_min: 0.5   # 碰撞惩罚权重最小值
  collision_alpha_max: 2.0   # 碰撞惩罚权重最大值
  boundary_alpha_min: 0.3    # 边界惩罚权重最小值
  boundary_alpha_max: 1.5    # 边界惩罚权重最大值
  stop_line_alpha_min: 0.2   # 停止线惩罚权重最小值
  stop_line_alpha_max: 1.0   # 停止线惩罚权重最大值
```

#### 舒适度参数
```yaml
reward:
  comfort_alpha_min: 0.1     # 舒适度惩罚权重最小值
  comfort_alpha_max: 0.5     # 舒适度惩罚权重最大值
  comfort_accel_threshold: 3.0    # 加速度舒适度阈值 (m/s²)
  comfort_jerk_threshold: 5.0     # 加加速度舒适度阈值 (m/s³)
```

#### 车道对齐参数
```yaml
reward:
  l_align_alpha_min: 0.1     # 车道对齐权重最小值
  l_align_alpha_max: 0.3     # 车道对齐权重最大值
  vel_align_alpha_min: 0.05  # 速度对齐权重最小值
  vel_align_alpha_max: 0.15  # 速度对齐权重最大值
  l_center_alpha_min: 0.1    # 车道中心对齐权重最小值
  l_center_alpha_max: 0.3    # 车道中心对齐权重最大值
  center_bias_alpha_min: 0.0 # 中心偏置参数最小值
  center_bias_alpha_max: 0.5 # 中心偏置参数最大值
```

#### 其他奖励参数
```yaml
reward:
  reverse_alpha_min: 0.2     # 倒车惩罚权重最小值
  reverse_alpha_max: 0.8     # 倒车惩罚权重最大值
  timestep_alpha: 0.01       # 时间步惩罚权重
  velocity_alpha: 0.1        # 速度奖励权重
```

### 观测生成参数 (observation)

#### 邻居检测参数
```yaml
observation:
  num_neighbors: 5           # 邻居数量
  horizon: 100.0             # 视野范围 (米)
```

#### 地图特征参数
```yaml
observation:
  num_w_lanes: 25            # 车道航点数量
  num_w_boundaries: 26       # 边界点数量
```

**说明**: 这些参数控制观测向量的维度。更多的邻居和地图特征会提供更丰富的观测信息，但也会增加计算开销。

### 仿真参数 (simulation)

#### 时间参数
```yaml
simulation:
  dt: 0.3                    # 时间步长 (秒)
  max_steps: 1000            # 最大仿真步数
```

#### 批量参数
```yaml
simulation:
  batch_size: 32             # 批次大小
  num_agents: 150            # 智能体数量
```

**说明**: 批次大小和智能体数量直接影响GPU内存使用和计算效率。

### 地图参数 (map)

#### 地图文件路径
```yaml
map:
  path: "data/maps/town01.json"    # 地图文件路径
  scale: 1.0                       # 地图缩放比例
```

## 配置文件示例

### 基础配置 (basic_config.yaml)
```yaml
# 基础配置，适用于开发和测试
dynamics:
  vehicle_length_min: 3.5
  vehicle_length_max: 4.5
  vehicle_width_min: 1.7
  vehicle_width_max: 2.0

reward:
  delta_goal_min: 3.0
  delta_goal_max: 4.0
  collision_alpha_min: 1.0
  collision_alpha_max: 1.5
  boundary_alpha_min: 0.5
  boundary_alpha_max: 1.0
  comfort_alpha_min: 0.2
  comfort_alpha_max: 0.3
  l_align_alpha_min: 0.15
  l_align_alpha_max: 0.25
  l_center_alpha_min: 0.15
  l_center_alpha_max: 0.25
  center_bias_alpha_min: 0.1
  center_bias_alpha_max: 0.3
  reverse_alpha_min: 0.3
  reverse_alpha_max: 0.5
  stop_line_alpha_min: 0.3
  stop_line_alpha_max: 0.6
  timestep_alpha: 0.01
  velocity_alpha: 0.1
  goal_speed: 2.5
  goal_reward: 1.0
  comfort_accel_threshold: 3.0
  comfort_jerk_threshold: 5.0

observation:
  num_neighbors: 3
  num_w_lanes: 20
  num_w_boundaries: 20
  horizon: 80.0

simulation:
  dt: 0.3
  max_steps: 500
  batch_size: 16
  num_agents: 50

map:
  path: "data/maps/town01.json"
  scale: 1.0
```

### 高性能配置 (high_performance_config.yaml)
```yaml
# 高性能配置，适用于大规模训练
dynamics:
  vehicle_length_min: 3.0
  vehicle_length_max: 6.0
  vehicle_width_min: 1.5
  vehicle_width_max: 2.5

reward:
  delta_goal_min: 2.0
  delta_goal_max: 5.0
  collision_alpha_min: 0.5
  collision_alpha_max: 2.0
  boundary_alpha_min: 0.3
  boundary_alpha_max: 1.5
  comfort_alpha_min: 0.1
  comfort_alpha_max: 0.5
  l_align_alpha_min: 0.1
  l_align_alpha_max: 0.3
  l_center_alpha_min: 0.1
  l_center_alpha_max: 0.3
  center_bias_alpha_min: 0.0
  center_bias_alpha_max: 0.5
  reverse_alpha_min: 0.2
  reverse_alpha_max: 0.8
  stop_line_alpha_min: 0.2
  stop_line_alpha_max: 1.0
  timestep_alpha: 0.01
  velocity_alpha: 0.1
  goal_speed: 2.5
  goal_reward: 1.0
  comfort_accel_threshold: 3.0
  comfort_jerk_threshold: 5.0

observation:
  num_neighbors: 5
  num_w_lanes: 25
  num_w_boundaries: 26
  horizon: 100.0

simulation:
  dt: 0.3
  max_steps: 1000
  batch_size: 32
  num_agents: 150

map:
  path: "data/maps/town01.json"
  scale: 1.0
```

## 配置加载

### Python代码中的配置加载
```python
import yaml
from randomize_components import load_config_from_yaml

# 加载配置文件
config = load_config_from_yaml('config/basic_config.yaml')

# 使用配置初始化模块
device = torch.device('cuda')
reward_calculator = RewardCalculator(config, device)
observation_generator = ObservationGenerator(road_network, config, device)
```

### 配置验证
```python
def validate_config(config):
    """验证配置参数的有效性"""
    required_sections = ['dynamics', 'reward', 'observation', 'simulation']
    
    for section in required_sections:
        if section not in config:
            raise ValueError(f"缺少必需的配置节: {section}")
    
    # 验证车辆参数
    dynamics = config['dynamics']
    if dynamics['vehicle_length_min'] >= dynamics['vehicle_length_max']:
        raise ValueError("车辆长度最小值必须小于最大值")
    
    # 验证奖励参数
    reward = config['reward']
    if reward['delta_goal_min'] >= reward['delta_goal_max']:
        raise ValueError("目标距离阈值最小值必须小于最大值")
    
    return True
```

## 最佳实践

### 参数调优建议

#### 奖励权重调优
1. **安全优先**: 确保碰撞和边界惩罚权重足够大
2. **渐进调优**: 从较小的权重开始，逐步增加
3. **平衡考虑**: 避免某个奖励组件过于主导

#### 性能优化
1. **批量大小**: 根据GPU内存调整批次大小
2. **智能体数量**: 平衡计算效率和训练效果
3. **观测维度**: 根据任务复杂度调整邻居和地图特征数量

### 环境特定配置

#### 城市环境
```yaml
observation:
  num_neighbors: 8           # 更多邻居
  horizon: 120.0             # 更大视野
  num_w_lanes: 30            # 更多车道特征
```

#### 高速公路环境
```yaml
reward:
  velocity_alpha: 0.2        # 更高速度奖励
  comfort_alpha_max: 0.3     # 更严格舒适度要求
```

#### 复杂交叉口
```yaml
observation:
  num_w_boundaries: 40       # 更多边界特征
  horizon: 150.0             # 更大视野范围
```

## 故障排除

### 常见配置问题

#### 内存不足
**症状**: CUDA out of memory错误
**解决方案**: 
- 减少batch_size
- 减少num_agents
- 减少num_neighbors或num_w_lanes

#### 训练不稳定
**症状**: 奖励值波动很大
**解决方案**:
- 调整奖励权重范围
- 增加timestep_alpha
- 调整comfort_alpha范围

#### 性能问题
**症状**: 训练速度慢
**解决方案**:
- 增加batch_size
- 减少观测特征数量
- 使用更小的地图

## 相关链接

- [返回主页](Home)
- [API参考](API-Reference)
- [测试指南](Testing-Guide)
- [部署指南](Deployment-Guide)
