# RewardCalculator 模块

## 概述

RewardCalculator 是 GIGAFLOW 项目中的奖励计算模块，负责为智能体计算各种奖励和惩罚。该模块遵循 GIGAFLOW 论文中描述的奖励结构，提供了完整的奖励计算功能，包括目标奖励、碰撞惩罚、离路惩罚、舒适度惩罚、车道对齐奖励、车道中心对齐奖励、速度奖励、倒车惩罚、停止线违规惩罚和时间步惩罚。

## 模块特性

- **完整奖励体系**: 实现GIGAFLOW论文中的所有奖励组件
- **GPU加速**: 完全基于PyTorch的GPU并行计算
- **批量处理**: 支持大规模智能体的批量奖励计算
- **参数随机化**: 支持奖励参数的随机采样
- **模块化设计**: 每个奖励组件可独立计算和测试

## 核心功能

### 奖励组件
- **目标奖励**: 基于距离和速度的目标达成奖励
- **安全惩罚**: 碰撞、离路、停止线违规等安全相关惩罚
- **舒适度惩罚**: 加速度和加加速度的舒适度控制
- **车道对齐**: 车道保持和中心对齐的奖励
- **速度奖励**: 基于车道角度的速度奖励
- **时间惩罚**: 时间步消耗的惩罚

### 批量计算
- 支持大规模智能体的并行奖励计算
- 高效的张量操作和内存管理
- 自动处理不同批次大小的计算

## 主要方法

### 初始化方法

#### `__init__(config: Dict, device: torch.device)`
初始化奖励计算器
- **参数**: 
  - `config` (Dict) - 包含奖励参数的配置字典
  - `device` (torch.device) - 计算设备 (CPU/GPU)
- **说明**: 初始化所有随机参数和固定参数，包括各种alpha值、目标速度、目标奖励等

### 奖励计算方法

#### `calculate_goal_reward(agent_positions, goal_positions, speeds, waypoint_reached)`
计算目标奖励
- **参数**: 
  - `agent_positions` (torch.Tensor) - 智能体位置 (B, M, 2) - (x, y)
  - `goal_positions` (torch.Tensor) - 目标位置 (B, M, 2)
  - `speeds` (torch.Tensor) - 智能体速度 (B, M)
  - `waypoint_reached` (torch.Tensor) - 是否到达路点 (B, M) - 布尔值
- **返回**: `torch.Tensor` - 目标奖励 (B, M)
- **公式**: `Rgoal = 1 if (||x-g|| < δgoal ∧ (waypoint_reached ∨ |v| < vgoal)) else 0`

#### `calculate_collision_penalty(agents_state, all_collisions)`
计算碰撞惩罚
- **参数**: 
  - `agents_state` (torch.Tensor) - 智能体状态张量 (B, M, N)
  - `all_collisions` (torch.Tensor) - 碰撞掩码 (B, M)，布尔值张量
- **返回**: `torch.Tensor` - 碰撞惩罚 (B, M)
- **公式**: `Rcollision = -(αcollision + 0.1|v|)1collision`

#### `calculate_offroad_penalty(offroad_mask)`
计算离路惩罚
- **参数**: `offroad_mask` (torch.Tensor) - 离路掩码 (B, M)，布尔值张量
- **返回**: `torch.Tensor` - 离路惩罚 (B, M)
- **公式**: `Roff-road = -αboundary1boundary`

#### `calculate_comfort_penalty(along, alat, along_jerk, alat_jerk)`
计算舒适度惩罚
- **参数**: 
  - `along` (torch.Tensor) - 纵向加速度 (B, M)
  - `alat` (torch.Tensor) - 横向加速度 (B, M)
  - `along_jerk` (torch.Tensor) - 纵向加加速度 (B, M)
  - `alat_jerk` (torch.Tensor) - 横向加加速度 (B, M)
- **返回**: `torch.Tensor` - 舒适度惩罚 (B, M)
- **公式**: `Rcomfort = -αcomfort * (1|along|>3 + 1|alat|>3 + 1|along_jerk|>5 ∨ |alat_jerk|>5)`

#### `calculate_lane_alignment_reward(theta_f, speeds, dt=0.3)`
计算车道对齐奖励
- **参数**: 
  - `theta_f` (torch.Tensor) - 车道角度误差 (B, M)，弧度
  - `speeds` (torch.Tensor) - 智能体速度 (B, M)
  - `dt` (float) - 时间步长，默认0.3
- **返回**: `torch.Tensor` - 车道对齐奖励 (B, M)
- **公式**: `R_{l-align} = α_{l-align} * Δt * (min(cos(θ_f), 0) + α_{vel-align} * min(cos(θ_f) * v, 0) + 0.0025 * (1 - |θ_f|/(π/2)))`

#### `calculate_lane_center_reward(theta_f, d, dt=0.3)`
计算车道中心对齐奖励
- **参数**: 
  - `theta_f` (torch.Tensor) - 车道角度误差 (B, M)
  - `d` (torch.Tensor) - Frenet坐标系中的横向距离 (B, M)
  - `dt` (float) - 时间步长，默认0.3
- **返回**: `torch.Tensor` - 车道中心对齐奖励 (B, M)
- **公式**: `R_{l-center} = -α_{l-center} * Δt * (1_{cos(θ_f) > 0.5} * |d - α_{center-bias}| - 0.05/exp(|d - α_{center-bias}| - 0.5))`

#### `calculate_velocity_reward(theta_f, speeds, dt=0.3)`
计算速度奖励
- **参数**: 
  - `theta_f` (torch.Tensor) - 车道角度误差 (B, M)
  - `speeds` (torch.Tensor) - 智能体速度 (B, M)
  - `dt` (float) - 时间步长，默认0.3
- **返回**: `torch.Tensor` - 速度奖励 (B, M)
- **公式**: `Rvelocity = αvelocity * Δt * max(cos(θ_f), 0.0) * 1_{|v| > 2.5}`

#### `calculate_reverse_penalty(speeds, dt=0.3)`
计算倒车惩罚
- **参数**: 
  - `speeds` (torch.Tensor) - 智能体速度 (B, M)
  - `dt` (float) - 时间步长，默认0.3
- **返回**: `torch.Tensor` - 倒车惩罚 (B, M)
- **公式**: `Rreverse = -αreverse * Δt * 1_{v < 0}`

#### `calculate_stop_line_penalty(stop_line_violation)`
计算停止线违规惩罚
- **参数**: `stop_line_violation` (torch.Tensor) - 停止线违规掩码 (B, M) - 布尔值
- **返回**: `torch.Tensor` - 停止线违规惩罚 (B, M)
- **公式**: `Rstop-line = -αstop-line * 1stop-line-violation`

#### `calculate_timestep_penalty(speeds, along, alat, dt=0.3)`
计算时间步惩罚
- **参数**: 
  - `speeds` (torch.Tensor) - 智能体速度 (B, M)
  - `along` (torch.Tensor) - 纵向加速度 (B, M)
  - `alat` (torch.Tensor) - 横向加速度 (B, M)
  - `dt` (float) - 时间步长，默认0.3
- **返回**: `torch.Tensor` - 时间步惩罚 (B, M)
- **公式**: `Rtimestep = -(αtimestep * Δt) * 1_{|v| > 0 ∨ |a| > 0}`

### 主要计算函数

#### `calculate(agents_state, all_collisions, offroad_mask, dt=0.3, goal_positions=None, waypoint_reached=None, stop_line_violation=None)`
为所有智能体计算总奖励
- **参数**: 
  - `agents_state` (torch.Tensor) - 智能体状态张量，形状为 (B, M, N)
    - B: 批次大小 (batch size)
    - M: 智能体数量
    - N: 状态维度 (论文中设置为10)
    - 状态字段: [x, y, heading, speed, along, alat, along_jerk, alat_jerk, theta_f, d]
  - `all_collisions` (torch.Tensor) - 碰撞掩码 (B, M)，布尔值张量
  - `offroad_mask` (torch.Tensor) - 离路掩码 (B, M)，布尔值张量
  - `goal_positions` (torch.Tensor) - 目标位置 (B, M, 2)
  - `waypoint_reached` (torch.Tensor) - 路点到达掩码 (B, M)，布尔值张量
  - `stop_line_violation` (torch.Tensor) - 停止线违规掩码 (B, M)，布尔值张量
- **返回**: `torch.Tensor` - 每个智能体的总奖励 (B, M)
- **说明**: 这是主要的计算函数，整合了所有奖励和惩罚组件，返回每个智能体的总奖励

### 辅助方法

#### `reset_episode()`
重置episode相关的随机参数
- **说明**: 在每个新episode开始时调用，重新采样所有随机参数

#### `_initialize_random_parameters()`
初始化所有随机参数
- **说明**: 内部函数，用于初始化所有随机参数

## 状态数据结构

智能体状态张量包含以下字段：
- `[0]`: x - 全局x坐标
- `[1]`: y - 全局y坐标  
- `[2]`: heading - 朝向角度 (弧度)
- `[3]`: speed - 速度大小
- `[4]`: along - 纵向加速度
- `[5]`: alat - 横向加速度
- `[6]`: along_jerk - 纵向加加速度
- `[7]`: alat_jerk - 横向加加速度
- `[8]`: theta_f - Frenet角度误差
- `[9]`: d - Frenet横向距离

## 奖励公式详解

### 目标奖励 (Goal Reward)
```
Rgoal = 1 if (||x-g|| < δgoal ∧ (waypoint_reached ∨ |v| < vgoal)) else 0
```
- 当智能体接近目标且满足速度条件时给予奖励
- δgoal是目标距离阈值，vgoal是目标速度

### 碰撞惩罚 (Collision Penalty)
```
Rcollision = -(αcollision + 0.1|v|)1collision
```
- 基于碰撞alpha参数和速度的惩罚
- 速度越快，碰撞惩罚越重

### 舒适度惩罚 (Comfort Penalty)
```
Rcomfort = -αcomfort * (1|along|>3 + 1|alat|>3 + 1|along_jerk|>5 ∨ |alat_jerk|>5)
```
- 惩罚过大的加速度和加加速度
- 阈值分别为3 m/s²和5 m/s³

### 车道对齐奖励 (Lane Alignment Reward)
```
R_{l-align} = α_{l-align} * Δt * (min(cos(θ_f), 0) + α_{vel-align} * min(cos(θ_f) * v, 0) + 0.0025 * (1 - |θ_f|/(π/2)))
```
- 鼓励车辆保持车道方向
- 包含速度对齐和角度对齐两个部分

## 测试功能

模块包含多个测试函数，用于验证各种奖励组件的正确性：

- `test_goal_reward()`: 测试目标奖励
- `test_collision_penalty()`: 测试碰撞惩罚
- `test_offroad_penalty()`: 测试离路惩罚
- `test_comfort_penalty()`: 测试舒适度惩罚
- `test_lane_alignment_reward()`: 测试车道对齐奖励
- `test_lane_center_reward()`: 测试车道中心对齐奖励
- `test_velocity_reward()`: 测试速度奖励
- `test_reverse_penalty()`: 测试倒车惩罚
- `test_stop_line_penalty()`: 测试停止线违规惩罚
- `test_timestep_penalty()`: 测试时间步惩罚

每个测试函数都会生成相应的可视化图表，帮助分析奖励组件的分布和特性。

## 使用示例

```python
import torch
from reward_calculator import RewardCalculator

# 初始化奖励计算器
device = torch.device('cuda')
config = load_config_from_yaml('config.yaml')
reward_calculator = RewardCalculator(config, device)

# 准备输入数据
batch_size, num_agents = 32, 150
agents_state = torch.randn(batch_size, num_agents, 10, device=device)
all_collisions = torch.zeros(batch_size, num_agents, dtype=torch.bool, device=device)
offroad_mask = torch.zeros(batch_size, num_agents, dtype=torch.bool, device=device)

# 计算总奖励
total_rewards = reward_calculator.calculate(
    agents_state, all_collisions, offroad_mask, dt=0.3
)

# 计算单个奖励组件
goal_rewards = reward_calculator.calculate_goal_reward(
    agent_positions, goal_positions, speeds, waypoint_reached
)
collision_penalties = reward_calculator.calculate_collision_penalty(
    agents_state, all_collisions
)
```

## 性能优化

### GPU并行计算
- 所有奖励计算都在GPU上进行
- 支持大规模智能体的批量计算
- 高效的张量操作和内存管理

### 内存优化
- 避免不必要的中间张量创建
- 使用就地操作减少内存占用
- 批量处理减少函数调用开销

## 相关链接

- [返回主页](Home)
- [API参考](API-Reference)
- [配置指南](Configuration-Guide)
- [测试指南](Testing-Guide)
