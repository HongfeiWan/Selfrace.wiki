# Dynamics 模块

## 概述

`Dynamics` 模块实现了批量化、高精度的车辆动力学与离散动作控制，核心包括：
- 离散动作空间（12个 jerk 组合），便于并行强化学习
- 解析化的运动学自行车模型更新，保证大步长下的数值稳定
- 完整的物理与数值约束（速度、加速度、jerk、转向角变化率等）

核心文件：`simulator/dynamics.py`

## 主要类与功能

### `class DiscreteActionSpace`
离散动作空间，提供 12 个 `(along_jerk, alat_jerk)` 组合供策略选择。

- 构造: `__init__(device: torch.device, config: Dict = None)`
  - **输入**: jerk 范围配置（可从 `simulator.dynamics` 读取），如 `min_longitudinal_jerk`, `max_longitudinal_jerk`, `min_lateral_jerk`, `max_lateral_jerk`
  - **行为**: 生成 `[[-15,-4], [-15,0], [-15,4], [-4,-4], ... , [4,4]]` 12个动作，并缓存为 GPU 张量
- `get_action(action_idx: torch.Tensor) -> torch.Tensor`
  - **输入**: 索引 `(N,)` 或标量
  - **输出**: `(N,2)` 或 `(2,)` jerk 动作
- `get_all_actions() -> torch.Tensor`
  - **输出**: `(12,2)` 所有动作

### `class KinematicBicycleModel`
解析化的运动学自行车模型，带离散动作接口与约束。

- 构造: `__init__(config: Dict, device: torch.device)`
  - **读取**: `simulator.dynamics` 下参数（或扁平兼容）
    - 几何与极限：`vehicle_wheelbase`, `vehicle_max_steer_angle`, `vehicle_length`, `vehicle_width`
    - 风格系数：`Cthrottle`, `Csteer`, `Cacc`, `Cvel`
    - 约束：`max_steering_rate`, `max/min_*_accel`, `max/min_*_jerk`, `max/min_velocity`
    - 数值稳定：`curvature_epsilon`, `steering_epsilon`, `straight_motion_threshold`
  - **副作用**: 创建 `DiscreteActionSpace`，延迟初始化内部控制状态

- `step(states: torch.Tensor, actions: torch.Tensor, dt: float) -> torch.Tensor`
  - **作用**: 用离散 jerk 控制更新一批车辆状态
  - **输入**:
    - `states`: `(N,4)` = `[x, y, yaw, speed]`
    - `actions`: `(N,)` 离散动作索引
    - `dt`: 时间步长
  - **过程**（要点）：
    - jerk → 加速度（应用 `Cthrottle/Csteer`）
    - 符号变化保护（纵向加速度/速度过零时的稳定处理）
    - 加速度/速度/横向加速度等约束裁剪
    - 目标转向角（由 `calculate_steering_angle`）与转向角变化率限制
    - 解析更新位姿（使用平均速度与平均朝向）
  - **输出**: `(N,4)` 下一步状态

- `reset_control_state() -> None`
  - **作用**: 重置内部控制状态（along/alat/steering），便于批次切换

- `calculate_steering_angle(alat: torch.Tensor, speed: torch.Tensor, epsilon: float = None) -> torch.Tensor`
  - **作用**: 由横向加速度与速度计算转向角，内含数值稳定保护
  - **输入**: `alat`, `speed`；可选 `epsilon`
  - **输出**: `steering_angle (rad)`

- `get_discrete_action_space() -> DiscreteActionSpace`
  - **作用**: 获取离散动作空间实例

## 输入/输出与形状
- DiscreteActionSpace
  - `get_action`: `(N,) -> (N,2)` 或 `() -> (2,)`
  - `get_all_actions`: `() -> (12,2)`
- KinematicBicycleModel
  - `step`: `(N,4), (N,), dt -> (N,4)`
  - `calculate_steering_angle`: `(N,), (N,) -> (N,)`

## 使用示例

```python
import torch
from simulator.dynamics import KinematicBicycleModel

# 假设从 default_config.yaml 读取到的部分配置
config = {
  'dynamics': {
    'vehicle_wheelbase': 2.9,
    'vehicle_max_steer_angle': 35.0,
    'vehicle_length': 4.5,
    'vehicle_width': 2.0,
    'Cthrottle': 1.0,
    'Csteer': 1.0,
    'Cacc': 1.0,
    'Cvel': 1.0,
    'max_steering_rate': 0.6,
    'max_longitudinal_accel': 2.5,
    'min_longitudinal_accel': -5.0,
    'max_lateral_accel': 4.0,
    'min_lateral_accel': -4.0,
    'max_velocity': 20.0,
    'min_velocity': -2.0,
  }
}

model = KinematicBicycleModel(config, device=torch.device('cuda'))
action_space = model.get_discrete_action_space()

# 批量状态 (N=3)
states = torch.tensor([
  [0.0, 0.0, 0.0, 5.0],
  [1.0, 1.0, 0.2, 3.0],
  [2.0, 0.0, -0.1, 8.0],
], device=model.device)

# 取三个离散动作
actions = torch.tensor([0, 5, 11], device=model.device)

next_states = model.step(states, actions, dt=0.3)
print(next_states.shape)  # torch.Size([3, 4])
```

## 设计要点
- 解析更新与平均量使用，减少大步长积分误差
- jerk→accel→speed 多层限制，稳定训练过程
- 动作空间与动力学严格匹配，避免策略-物理不一致

## 相关链接
- [返回主页](Home)
- [Collision](Collision)
- [Configuration-Guide](Configuration-Guide)
- [ObservationGenerator](ObservationGenerator)
