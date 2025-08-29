# Simulator 模块

## 概述

`Simulator` 模块封装了批量交通仿真的主循环逻辑。核心类 `TeraflowSimulator` 负责：
- 读取配置并初始化所有子模块（RoadNetwork、SpatialHash、Dynamics、Offroad、Collision、Observation、Reward、PathPlanner、WorldInitializer）
- 批量环境 `B = num_envs` 的重置与步进
- 串联离路/碰撞检测、Frenet 计算、观测生成与奖励计算

核心文件：`simulator/simulator.py`

## TeraflowSimulator 类

### 构造: `__init__(config: Dict, device: torch.device)`
- **作用**: 解析配置并初始化仿真所需的全部组件与共享结构
- **关键配置**: `config['simulator']` 下字段：`num_envs`, `sim_dt`, `map_path`, `hash`, `observation` 等
- **初始化流程**:
  1) `RoadNetwork` 地图加载，提供几何与查询接口
  2) 共享 `SpatialHash`：基于地图边界与 `hash_cell_size` 初始化
  3) `KinematicBicycleModel` 动力学
  4) `OffroadChecker`（共享哈希）
  5) `CollisionChecker`（共享哈希）
  6) `WorldInitializer`：负责初始状态生成
  7) `ObservationGenerator`：生成局部观测（可传入共享哈希）
  8) `RewardCalculator`：计算奖励
  9) `PathPlanner`：路径规划器（自动加载路网图）
  10) 预分配/占位仿真状态张量句柄

### reset: `reset() -> torch.Tensor`
- **作用**: 重置所有并行环境并返回初始观测
- **输出**: `(B, M, obs_dim)` 初始观测
- **流程**:
  - 重置动力学内部控制状态（避免跨 episode 尺寸不一致）
  - 使用 `WorldInitializer.initialize_world(num_envs)` 生成一批世界状态与起始 quad_id
  - 重置奖励风格参数
  - 生成初始观测：`ObservationGenerator.generate(agents_state)`
  - 初始化路径规划：为激活智能体分配目标 quad 并调用 `PathPlanner.plan_path`
  - 返回初始观测

### step: `step(actions: torch.Tensor, debug_collision: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]`
- **作用**: 推进一个时间步，驱动动力学、检测、安全度量与奖励
- **输入**:
  - `actions`: (B, M, 1) 或可展开至 (B, M) 的离散动作索引
  - `debug_collision`: 是否启用碰撞调试
- **输出**:
  - `observation`: (B, M, obs_dim)
  - `reward`: (B, M)
  - `done`: (B, M) 终止标记（碰撞/离路/目标达成）
  - `info`: 预留字典（当前实现未使用）
- **流程要点**:
  1) 动力学：对激活体取出 `[:,:4]` 状态与动作索引，经 `KinematicBicycleModel.step` 更新回状态张量
  2) 离路检测：取 `[x,y,yaw,length,width]` 形状 (N_active,5) 批量判定
  3) 碰撞检测：`CollisionChecker.check(states_t0, states_t1, ...)`
  4) Frenet：`RoadNetwork.calculate_frenet_coordinates(..., spatial_hash)`
  5) 观测：`ObservationGenerator.generate`
  6) 奖励：`_calculate_reward` 汇总各项指标
  7) 终止：`done = collision | offroad | goal_reached`

### _calculate_reward: `_(...) -> Tuple[torch.Tensor, torch.Tensor]`
- **作用**: 组织奖励计算所需扩展状态，并调用 `RewardCalculator.calculate`
- **输入**:
  - `all_collisions`、`offroad_mask`、`d`、`theta_f`、`actions`
- **输出**:
  - `reward` (B, M)
  - `goal_reached` (B, M)
- **扩展状态结构**: `extended_state` (B, M, 10)
  - [0:4] = `[x, y, heading, speed]`
  - [4:5] = `along, alat`（来自动力学当前加速度，未激活填 0）
  - [6:7] = `along_jerk, alat_jerk`（由离散动作索引映射）
  - [8:9] = `theta_f, d`（Frenet 角度/横向误差）

### _initialize_path_planning: `() -> None`
- **作用**: 为所有激活智能体分配目标，并批量生成路径规划 `(B,M,L,2)`
- **输入/输出**: 无（内部写入成员 `agents_goal_quad_ids`, `agents_path_plans`）

## 可调用的数据结构与变量（成员变量）

- `config`: 原始配置字典
- `device`: 设备
- `num_envs`: 并行环境数 B
- `dt`: 时间步长
- `map_path`: 地图 JSON 路径
- `road_network`: `RoadNetwork` 实例（含 `quads_vertices/quad_centerlines/...`）
- `spatial_hash`: 共享 `SpatialHash` 实例
- `dynamics_model`: `KinematicBicycleModel` 实例
- `offroad_checker`: `OffroadChecker` 实例
- `collision_checker`: `CollisionChecker` 实例
- `world_initializer`: `WorldInitializer` 实例
- `observation_generator`: `ObservationGenerator` 实例
- `reward_calculator`: `RewardCalculator` 实例
- `path_planner`: `PathPlanner` 实例
- `agents_state`: (B, M, 7) 主状态：`[x, y, yaw, speed, length, width, active]`
- `agents_start_quad_ids`: (B, M) 初始 quad_id
- `agents_goal_quad_ids`: (B, M) 目标 quad_id
- `agents_path_plans`: (B, M, L, 2) 路径坐标
- `extend_state`: (B, M, 10) 上次奖励计算的扩展状态缓存

## 使用示例

```python
import yaml, torch
from simulator.simulator import TeraflowSimulator

with open('configs/default_config.yaml', 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

sim = TeraflowSimulator(cfg, device=torch.device('cuda:0'))
obs = sim.reset()                 # (B,M,obs_dim)
actions = torch.zeros(cfg['simulator']['num_envs'], cfg['simulator']['max_agents_num'], 1, dtype=torch.long, device=sim.device)
obs, rew, done = sim.step(actions)[:3]
```

## 相关链接
- [返回主页](Home)
- [RoadNetwork](RoadNetwork)
- [Dynamics](Dynamics)
- [Observation](Observation)
- [OffroadChecker](OffroadChecker)
- [Collision](Collision)
- [Goals](Goals)
- [Configuration-Guide](Configuration-Guide)
