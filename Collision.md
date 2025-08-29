# Collision 模块

## 概述

`Collision` 模块提供高性能、全批处理化的碰撞检测，适配大规模并行的多智能体仿真。其核心包括：
- 宽阶段（Broad Phase）：基于共享的 `SpatialHash` 空间哈希加速筛选候选对
- 窄阶段（Narrow Phase）：向量化的连续碰撞检测（t0→t1 线段与AABB相交测试）
- 完整 GPU 张量化实现，支持 B×M 规模的大批量检测

该模块的主类为 `CollisionChecker`，依赖 `utils/spatial_hash.py` 中的 `SpatialHash`。

## 依赖
- `torch`, `numpy`
- `utils/spatial_hash.py` 提供的 `SpatialHash`

## 类与函数

### `class CollisionChecker`
构造一个批处理碰撞检测器。

#### `__init__(config: Dict, spatial_hash: SpatialHash)`
- **作用**: 初始化碰撞检测器，解析空间哈希与物理范围，估算宽阶段上限。
- **参数**:
  - `config`: 配置字典。常用键：
    - `simulator.hash.hash_cell_size`: 网格单元大小（米）
    - `simulator.hash.map_extent_m`: 地图边长（米）
    - `simulator.sim_dt`: 时间步长（秒）
    - `simulator.max_speed`: 最大速度（m/s）
    - `simulator.vehicle_length`: 车辆长度（米）
    - `max_neighbors`: 宽阶段保留的邻居上限
  - `spatial_hash`: 共享的 `SpatialHash` 实例
- **返回**: None

#### `check(states_t0: torch.Tensor, states_t1: torch.Tensor, static_obstacles: Optional[torch.Tensor] = None, debug: bool = False, debug_env_idx: int = 0) -> torch.Tensor | Tuple[torch.Tensor, Dict]`
- **作用**: 执行完整的动态（以及可选静态）碰撞检测。
- **输入张量形状**:
  - `states_t0`, `states_t1`: `[B, M, 7]`，字段含义：`(x, y, yaw, speed, length, width, active)`
  - `static_obstacles`（可选）: `[O, 4, 2]`，每个障碍物的四个顶点（世界坐标）
- **输出**:
  - `final_collisions`: `[B, M]` 布尔张量，是否发生碰撞
  - 若 `debug=True`，还会返回调试信息字典 `{'broad_phase': ...}`

#### `_broad_phase_vectorized(active_mask, verts_t0, verts_t1, debug=False, debug_env_idx=0)`
- **作用**: 调用共享 `SpatialHash` 的 `query_dynamic_pairs`，筛选候选对
- **输入**:
  - `active_mask`: `[B, M]` 激活掩码
  - `verts_t0/verts_t1`: `[B, M, 4, 2]` 顶点
- **输出**:
  - `candidate_pairs`: `[B, M, K]` 候选对索引（-1 表示无）
  - `debug_info`（可选）

#### `_narrow_phase_vectorized(candidate_pairs, active_mask, states_t0, states_t1, verts_t0, verts_t1)`
- **作用**: 对候选对进行连续碰撞检测（双向检测）。
- **输入/输出**:
  - 见函数签名；输出为 `[B, M]` 布尔张量。

#### `_get_world_vertices(states)`
- **作用**: 将 `(x,y,yaw,length,width)` 转为四顶点世界坐标。
- **输入**: `[B, M, 7]`
- **输出**: `[B, M, 4, 2]`

#### `_transform_points_to_local_frame(points, ref_state)`
- **作用**: 将一批点变换到参考智能体的局部坐标系。
- **输入**: `points: [..., N, 2]`, `ref_state: [..., 7]`
- **输出**: 与 `points` 同形状

#### `_check_one_way_collision(ref_states_t0, ref_states_t1, mov_verts_t0, mov_verts_t1)`
- **作用**: 单向连续碰撞检测：移动物体相对参考物体的AABB进行线段相交测试。
- **输入**:
  - `ref_states_t0/t1`: `[..., 7]`
  - `mov_verts_t0/t1`: `[..., 4, 2]`
- **输出**: `[...,]` 布尔张量，是否发生碰撞

#### `_line_segment_aabb_intersection(p0, p1, aabb_min, aabb_max)`
- **作用**: Slab 方法检测线段与AABB是否相交。
- **输入**: `p0, p1, aabb_min, aabb_max` 形状匹配的张量
- **输出**: 布尔张量

#### `_check_static_collisions(states_t0, states_t1, static_obstacles)`
- **作用**: 动态-静态批量碰撞检测，静态物体视作固定AABB。
- **输入**:
  - `states_t0/states_t1`: `[B, M, 7]`
  - `static_obstacles`: `[O, 4, 2]`
- **输出**: `[B, M]` 布尔张量

## 使用示例

```python
import torch
from utils.spatial_hash import SpatialHash
from simulator.collision import CollisionChecker

# 构造 SpatialHash（示例）
cell_size = 5.0
min_bounds = torch.tensor([-5000.0, -5000.0])
max_bounds = torch.tensor([ 5000.0,  5000.0])
spatial_hash = SpatialHash(cell_size, min_bounds, max_bounds, device=torch.device('cuda'))

# 构造配置
config = {
  'simulator': {
    'hash': {
      'hash_cell_size': 5.0,
      'map_extent_m': 10000.0
    },
    'sim_dt': 0.3,
    'max_speed': 25.0,
    'vehicle_length': 4.5
  },
  'max_neighbors': 30,
}

checker = CollisionChecker(config, spatial_hash)

# 批量状态：B=2, M=3
states_t0 = torch.zeros(2, 3, 7)
states_t1 = torch.zeros(2, 3, 7)
states_t0[..., 6] = 1.0
states_t1[..., 6] = 1.0

collisions = checker.check(states_t0, states_t1)
print(collisions.shape)  # torch.Size([2, 3])
```

## 设计要点与性能
- 将宽阶段与窄阶段完全向量化，避免 Python 循环
- 使用共享 `SpatialHash`，可与观测/邻居查询模块共用网格
- 对大地图采用稀疏/分块思想（由 `SpatialHash` 持有），提升可扩展性

## 相关链接
- [返回主页](Home)
- [ObservationGenerator](ObservationGenerator)
- [RandomizeComponents](RandomizeComponents)
- [Configuration-Guide](Configuration-Guide)
