# 配置指南

## 概述

本文档基于当前的 `configs/default_config.yaml`，系统化介绍 Selfrace 的配置体系、字段含义与使用建议。配置文件采用 YAML，顶层主要包含两个部分：`simulator` 与 `training`。

## 配置文件结构

```yaml
simulator:
  device: "cuda:0"
  num_envs: 100
  sim_dt: 0.3
  max_agents_num: 150
  num_npc_vehicles: 150
  map_path: "./maps/processed_map_Town01_stitched.json"

  dynamics:
    use_discrete_actions: true
    action_space_size: 12
    vehicle_length_min: 0.8
    vehicle_length_max: 7.0
    vehicle_width_min: 0.8
    vehicle_width_max: 3.0
    vehicle_length: 4.5
    vehicle_width: 2.0
    vehicle_wheelbase: 2.9
    vehicle_max_steer_angle: 35.0
    Cthrottle: 1.0
    Csteer: 1.0
    Cacc: 1.0
    Cvel: 1.0
    max_steering_rate: 0.6
    max_longitudinal_accel: 2.5
    min_longitudinal_accel: -5.0
    max_lateral_accel: 4.0
    min_lateral_accel: -4.0
    max_velocity: 20.0
    min_velocity: -2.0
    max_longitudinal_jerk: 4
    min_longitudinal_jerk: -15.0
    max_lateral_jerk: 4.0
    min_lateral_jerk: -4.0
    curvature_epsilon: 1e-8
    steering_epsilon: 1e-5
    straight_motion_threshold: 1e-5

  observation:
    local_state_dim: 7
    neighbor_feature_dim: 7
    waypoint_feature_dim: 2
    boundary_feature_dim: 2
    num_neighbors: 20
    num_w_lanes: 25
    num_w_boundaries: 26
    horizon: 100.0

  hash:
    hash_cell_size: 5
    grid_width: 1000
    grid_height: 1000
    map_extent_m: 10000.0

  reward:
    delta_goal_min: 2.0
    delta_goal_max: 12.0
    v_goal: 3.0
    goal_reward: 1.0
    collision_alpha_min: 0.0
    collision_alpha_max: 3.0
    collision_speed_mult: 0.1
    boundary_alpha_min: 0.0
    boundary_alpha_max: 3.0
    comfort_alpha_min: 0.0
    comfort_alpha_max: 0.1
    l_align_alpha_min: 2.5e-4
    l_align_alpha_max: 2.5e-2
    vel_align_alpha_min: 0.0
    vel_align_alpha_max: 1.0
    l_center_alpha_min: 2.5e-4
    l_center_alpha_max: 7.5e-3
    center_bias_alpha_min: -0.5
    center_bias_alpha_max: 0.5
    velocity_alpha: 2.5e-3
    reverse_alpha_min: 2.5e-4
    reverse_alpha_max: 7.5e-3
    stop_line_alpha_min: 0.0
    stop_line_alpha_max: 1.0
    timestep_alpha: 2.5e-5

training:
  distributed:
    backend: "nccl"
    init_method: "tcp://localhost:12355"

  batch_size: 256000
  batch_size_per_gpu: 3000
  iteration: 10000
  rollout_length: 128
  ppo_epochs: 3

  gamma: 0.999
  gae_lambda: 0.95
  max_episode_length: 1200

  clip_ratio: 0.2
  learning_rate: 0.0005
  entropy_coef: 0.01
  value_loss_coef: 0.5
  max_grad_norm: 0.5

  value_clip_ratio: null
  lr_schedule: "cosine"
  precision: "16-bit"

  advantage_filter_threshold: 0.01
  advantage_filter_beta: 0.25

  total_timesteps: 1_000_000_000_000

  checkpoint_interval: 100
  checkpoint_dir: "./training/checkpoints"
  log_interval: 10

  experience_buffer_capacity: 50000
  min_buffer_size_for_training: 1000

  weight_init:
    type: "orthogonal"
    gain: 1.0
    bias_zero: true

  network:
    encoder_dim: 64
    simple_feature_dims: [7, 256, 10, 4]
    permutation_feature_dims: [52, 50, 20, 140]
    network_dim: 1024
    num_actions: 12
```

## 分类详解

### 1) simulator 顶层
- `device`: 主要计算设备，如 `cuda:0`。
- `num_envs`: 并行环境数量。
- `sim_dt`: 模拟时间步长 (秒)。
- `max_agents_num`: 每个环境的最大智能体上限。
- `num_npc_vehicles`: 实际生成的NPC车辆数量，应不大于 `max_agents_num`。
- `map_path`: 预处理地图 JSON 路径（见 Preprocessor 文档）。

### 2) simulator.dynamics 车辆动力学与控制
- `use_discrete_actions`: 是否使用离散动作空间（12个预设动作）。
- `action_space_size`: 动作空间大小。
- 车辆外形边界：`vehicle_length_min/max`, `vehicle_width_min/max`（用于随机化范围）。
- 车辆标称尺寸：`vehicle_length`, `vehicle_width`, `vehicle_wheelbase`。
- 车辆能力上限：`vehicle_max_steer_angle`（度），`max_velocity/min_velocity`（m/s）。
- 驾驶风格系数：`Cthrottle`, `Csteer`, `Cacc`, `Cvel`（用于缩放控制/约束）。
- 速率/加速度/jerk 约束：`max_steering_rate`，各方向 `max/min_*_accel` 与 `max/min_*_jerk`。
- 数值稳定性参数：`curvature_epsilon`, `steering_epsilon`, `straight_motion_threshold`。

使用建议：在大规模训练时，先固定 `vehicle_*` 标称值，逐步放开随机范围；离散动作空间更稳定，便于大规模并行。

### 3) simulator.observation 观测空间与视野
- 特征维度：
  - `local_state_dim`: 自车局部状态维度（x,y,yaw,speed,length,width,active）。
  - `neighbor_feature_dim`: 邻居特征维度（dx,dy,vx,vy,length,width,active）。
  - `waypoint_feature_dim`: 车道点特征维度（dx,dy）。
  - `boundary_feature_dim`: 边界点特征维度（dx,dy）。
- 视野/数量：`num_neighbors`, `num_w_lanes`, `num_w_boundaries`, `horizon` (m)。

使用建议：逐步调大 `num_neighbors` 与 `horizon`，在准确性与吞吐之间权衡。

### 4) simulator.hash 空间哈希
- 两种指定方式：
  - 直接给定 `hash_cell_size`（推荐 5m）。
  - 或通过 `grid_width/grid_height` 与 `map_extent_m` 计算（如同时设置，以 `grid_*` 优先）。

### 5) simulator.reward 奖励/惩罚
- 目标奖励：`delta_goal_min/max`（距离阈值均匀采样）、`v_goal`、`goal_reward`。
- 碰撞相关：`collision_alpha_min/max`、`collision_speed_mult`。
- 离路相关：`boundary_alpha_min/max`。
- 舒适度：`comfort_alpha_min/max`。
- 车道对齐：`l_align_alpha_min/max`、`vel_align_alpha_min/max`。
- 居中对齐：`l_center_alpha_min/max`、`center_bias_alpha_min/max`。
- 速度奖励：`velocity_alpha`。
- 倒车/停止线：`reverse_alpha_min/max`、`stop_line_alpha_min/max`。
- 时间步代价：`timestep_alpha`。

使用建议：先保证安全项（碰撞/离路）惩罚足够大，再调优舒适与效率项。

### 6) training 训练配置
- 分布式：`distributed.backend`（如 nccl），`distributed.init_method`。
- 批大小：`batch_size`（全局）、`batch_size_per_gpu`（每卡）。
- 训练时序：`iteration`（总迭代计数）、`rollout_length`、`ppo_epochs`。
- PPO参数：`gamma`、`gae_lambda`、`clip_ratio`、`learning_rate`、`entropy_coef`、`value_loss_coef`、`max_grad_norm`、`value_clip_ratio`（可为 null）。
- 调度/精度：`lr_schedule`（如 cosine）、`precision`（如 16-bit AMP）。
- 优势过滤：`advantage_filter_threshold`、`advantage_filter_beta`。
- 规模：`total_timesteps`（目标总步数）。
- 日志与检查点：`checkpoint_interval`、`checkpoint_dir`、`log_interval`。
- 经验缓冲：`experience_buffer_capacity`、`min_buffer_size_for_training`。
- 权重初始化：`weight_init`（`type/gain/bias_zero`）。
- 网络结构（与环境对齐）：`network.encoder_dim`、`simple_feature_dims`（S/G/reward/风格）、`permutation_feature_dims`（road_boundary, lane_points, stop_lines, other_agents）、`network_dim`、`num_actions`。

使用建议：
- 大规模训练优先保证 `batch_size_per_gpu` 与显存匹配；不足时降低 `num_neighbors/num_w_lanes`。
- 使用 `cosine` 学习率调度和 16-bit AMP 提升吞吐。

## 配置加载示例

```python
import yaml

with open('configs/default_config.yaml', 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

sim = cfg['simulator']
train = cfg['training']

# 示例：读取地图路径与观测设置
map_path = sim['map_path']
num_neighbors = sim['observation']['num_neighbors']

# 示例：读取奖励范围
reward_cfg = sim['reward']
delta_goal_min = reward_cfg['delta_goal_min']
delta_goal_max = reward_cfg['delta_goal_max']

# 示例：网络配置
net_cfg = train['network']
num_actions = net_cfg['num_actions']
```

## 最佳实践
- 资源优先：先在 `simulator.observation` 控制视野规模以匹配算力，再放开 `training.batch_size`。
- 奖励调优：先安全后效率，逐步放开 `velocity_alpha` 与舒适度上限。
- 日志与检查点：增大 `checkpoint_interval` 可减少IO；`log_interval` 取 10 便于观测趋势。

## 故障排除
- CUDA OOM：降低 `batch_size_per_gpu`、`num_neighbors`、`num_w_lanes`，或缩小 `network_dim`。
- 训练不稳定：减小 `clip_ratio` 或增大 `value_loss_coef`；检查奖励范围是否过宽。
- 吞吐不足：启用 `precision: 16-bit`、`lr_schedule: cosine`，并优化数据加载与并行环境数量。

## 相关链接
- [返回主页](Home)
- [Preprocessor](Preprocessor)
- [RandomizeComponents](RandomizeComponents)
- [测试指南](Testing-Guide)
- [部署指南](Deployment-Guide)
