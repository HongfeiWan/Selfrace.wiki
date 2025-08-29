# WorldInitializer 模块

## 概述

`WorldInitializer` 负责在模拟开始时为一批并行环境（batch）生成有效的初始交通流：车辆均在道路上、且不存在初始碰撞。其核心通过并行生成候选、批量几何/碰撞校验与按掩码筛除的方式，快速得到高质量初始场景。

核心文件：`simulator/world_init.py`

## 职责
- 批量生成初始车辆状态 `(x, y, yaw, speed, length, width, active)`
- 确保车辆位于道路内（结合 `OffroadChecker`）
- 确保无初始碰撞（结合 `CollisionChecker`）
- 输出初始 `agents_state`、主车索引与起始 `quad_id`

## 初始化

### 构造: `__init__(road_network: RoadNetwork, offroad_checker: OffroadChecker, collision_checker: CollisionChecker, config: Dict)`
- **依赖**:
  - `road_network`: 提供几何/中心线等信息与设备 `device`
  - `offroad_checker`: 提供批量离路判定接口
  - `collision_checker`: 提供批量碰撞检测接口
- **配置**（来自 `config['simulator']`）:
  - `max_agents_num`: 每环境最大智能体槽位 M
  - `num_npc_vehicles`: 每环境实际生成的智能体数量（≤ M）
  - `vehicle_length`, `vehicle_width`: 标称尺寸（用于初始状态）
  - `vehicle_init_speed_range`: 初速范围 `(v_min, v_max)`
  - `observation.local_state_dim`: 本项目使用的局部状态维度（通常为 7）

## 核心方法

### `_generate_states_on_quads(quad_indices: torch.Tensor) -> torch.Tensor`
- **作用**: 基于给定 `quad` 索引，在各自中心线上随机取点，生成 `(N, 7)` 的候选车辆状态
- **输入**: `quad_indices`：(N,)
- **输出**: `(N, 7)` = `[x, y, yaw, speed, length, width, active=1.0]`
- **细节**:
  - 在 `RoadNetwork.quad_centerlines` 上用随机比例 `t∈[0,1]` 线性插值采样位置
  - `yaw` 取中心线方向 `atan2(dy, dx)`
  - `speed` 从给定范围均匀采样
  - 尺寸固定为配置中的标称值

### `initialize_world(num_envs: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]`
- **作用**: 生成 `num_envs` 个环境的初始状态，并保证“在路内且无碰撞”
- **输出**:
  - `agents_state`: `(B, M, 7)` 初始状态张量
  - `ego_agents_idx`: `(B,)` 主车索引（当前实现置零）
  - `agents_start_quad_ids`: `(B, M)` 对应起始 `quad_id`（无效为 -1）
- **流程**（批量与向量化）：
  1) 计算总生成数 `total_agents = B * num_npc_vehicles`
  2) 为所有 agent 采样 `spawn_quad_indices ∈ [0, num_quads)`
  3) `_generate_states_on_quads` → `(total_agents,7)`，再 reshape 为 `(B, num_npc_vehicles, 7)`
  4) 写入 `agents_state[:, :num_npc_vehicles]`
  5) 离路检查：取 `[x,y,yaw,length,width]` → `(B*num_npc_vehicles,5)` 批量判定
  6) 碰撞检查：`CollisionChecker.check(agents_state, agents_state)` → `(B, M)`
  7) `invalid = ~is_on_road | collision_mask`，对无效位置置 `active=0`
  8) 记录有效 `quad_id` 至 `agents_start_quad_ids`（对有效掩码按位写入）

## 可调用的数据结构与变量（成员变量）
- `road_network`: `RoadNetwork` 实例，含 `device`、几何张量（`quad_centerlines`、`quads_vertices` 等）
- `offroad_checker`: `OffroadChecker` 实例
- `collision_checker`: `CollisionChecker` 实例
- `device`: 设备（与 `road_network.device` 一致）
- `config`: 原始配置
- `max_agents`: 每环境最大智能体数 M（= `max_agents_num`）
- `num_agents_per_env`: 每环境实际生成数（= `num_npc_vehicles`）
- `vehicle_length`, `vehicle_width`: 初始尺寸
- `speed_range`: 初速范围 `(v_min, v_max)`
- `local_state_dim`: 局部状态维度（通常为 7）

## 使用示例

```python
import torch, yaml
from simulator.road import RoadNetwork
from simulator.offroad import OffroadChecker
from simulator.collision import CollisionChecker
from simulator.world_init import WorldInitializer
from utils.spatial_hash import SpatialHash

cfg = yaml.safe_load(open('configs/default_config.yaml', 'r', encoding='utf-8'))
device = torch.device('cuda')
road = RoadNetwork(cfg['simulator']['map_path'], device)
# 共享 SpatialHash（示例范围）
all_verts = road.quads_vertices.view(-1, 2)
min_bounds, _ = torch.min(all_verts, dim=0)
max_bounds, _ = torch.max(all_verts, dim=0)
spatial_hash = SpatialHash(cfg['simulator']['hash']['hash_cell_size'], min_bounds, max_bounds, device)

off = OffroadChecker(road, spatial_hash)
col = CollisionChecker(cfg, spatial_hash)
wi = WorldInitializer(road, off, col, cfg)

agents_state, ego_idx, agents_start_quad_ids = wi.initialize_world(num_envs=cfg['simulator']['num_envs'])
print(agents_state.shape, ego_idx.shape, agents_start_quad_ids.shape)
```

## 相关链接
- [返回主页](Home)
- [Simulator](Simulator)
- [RoadNetwork](RoadNetwork)
- [OffroadChecker](OffroadChecker)
- [Collision](Collision)
- [Observation](Observation)
- [Configuration-Guide](Configuration-Guide)
