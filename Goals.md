# Goals 模块

## 概述

`Goals` 模块提供路径规划与路网图（waypoint graph）的高性能 GPU 加速能力，核心包含：
- `PathPlanner`: 负责加载地图/路口数据、预处理张量结构，并提供批量路径拼接与规划
- `WaypointGraphGPU`: 将路网图预处理为 GPU 常驻结构，支持固定长度的批量最短路径查询

核心文件：`simulator/goals.py`

## PathPlanner 类

### 构造: `__init__(map_path: str, device: torch.device)`
- **作用**: 加载并预处理地图（processed_map_*.json）与路口数据（cross_data_processed_map_*.json），将核心字段转换为 GPU 张量与高效索引结构，为后续路径规划做准备。
- **输入**:
  - `map_path`: 地图文件路径（`processed_map_*.json`）
  - `device`: 设备（如 `torch.device('cuda')`）
- **初始化阶段存入 self 的关键变量（汇总）**：
  - 地图/设备
    - `self.device`: 当前设备
  - 直路筛选
    - `self.filtered_quad_indices`: 直路 quad 的 polyId 列表 (int32)
  - Cross（路口）相关（均为 GPU 张量化）
    - `self.cross_data`: 按 `cross_id` 存储的字典，字段包含：
      - `start_waypoint_ids`, `start_x`, `start_y`, `start_road_id`, `start_lane_id`
      - `end_waypoint_ids`, `end_x`, `end_y`, `end_road_id`, `end_lane_id`
      - `paths`: 列表，每个 path 含 `from_end_*`、`to_start_*` 与 `path_quad_ids`
  - 全局车道航点（global_w_lane_waypoints）
    - `self.global_w_lane_waypoints`: 结构化张量字典，含 `x,y,z,direction_x,y, routing_poly_id, carla_waypoint_info{road_id,lane_id,s}`
    - `self.lanes`: `(road_id,lane_id) -> waypoint 索引 Tensor`（按 s 排序并做最小距离过滤）
    - `self.waypoint_to_lane`: 查询映射，含 `waypoint_ids, road_ids, lane_ids, lane_indices_tensor, lane_lengths`
  - 路块（quads）
    - `self.quads_info`: 结构化张量字典，含 `polyId, road_id, lane_id, center_x,y, direction_x,y`
    - `self.filtered_quad_indices_idx`: 将 `filtered_quad_indices` 的 polyId 映射为索引空间后的 Tensor
  - quad 邻接/匹配加速
    - `self.all_quad_ids_flat, self.all_cross_ids_flat, self.all_path_indices_flat`: 汇总所有路口路径上的 quad 序列，用于批量最近邻匹配
    - `self.cross_quad_centers_x/y`, `self.cross_quad_directions_x/y`: 对应 quad 的中心/方向
    - `self.nearest_neighbor_tensors`: 针对“非直路 quad”的最近邻缓存（包含最近 cross/path 与相关路径片段）
    - `self.nearest_neighbor_info`: 保持字典格式的向后兼容视图
  - quad 到 waypoint 的映射
    - `self.quad_to_next_waypoint_quad_ids/values`: 直路起点 quad → lane 首个 waypoint
    - `self.quad_to_prev_waypoint_quad_ids/values`: 直路终点 quad → lane 末端 waypoint
  - cross 全量匹配表
    - `self.all_end_ids/all_end_cids`: 汇总所有 cross 的 end waypoint 映射
    - `self.all_start_ids/all_start_cids`: 汇总所有 cross 的 start waypoint 映射
  - WaypointGraphGPU
    - `self.waypoint_graph_gpu`: GPU 常驻路网图对象（若初始化失败则为 None）

> 以上所有结构均位于 GPU 上（与 `self.device` 对齐），方便后续完全张量化的批量查询与拼接。

### `plan_path(start_quad_id: torch.Tensor, goal_quad_id: torch.Tensor) -> torch.Tensor`
- **作用**: 基于起止 quad_id 批量生成拼接路径，综合 lane 段 + waypoint_graph 段，并左对齐与截断。
- **输入**:
  - `start_quad_id`: `(B,M,1)` 起点 quad_id（int）
  - `goal_quad_id`: `(B,M,1)` 终点 quad_id（int）
- **输出**:
  - `path`: `(B,M,128,2)` 左对齐、定长（默认 128）的 2D 坐标路径（无效位置置 -1）

## Path_plan实现原理：直路与最近邻匹配，判定与三段拼接

在 `plan_path` 中，针对起点与终点 quad 会分别走“直路分支”或“最近邻匹配分支”。核心思想是：
- 若 quad 属于“直路集合”（`filtered_quad_indices`），可直接映射到所在车道的首/末端 waypoint，作为 lane 段的开始/结束；
- 若不属于“直路集合”，则在已缓存的 cross 路径集合中，找到方向一致且距离最近的 cross 路段切入点（或切出点），生成 lane 段；
- 中间段统一由路网图（`WaypointGraphGPU`）提供固定长度的最短路径节点序列；
- 最后将起点 lane 段 + graph 段 + 终点 lane 段三段拼接，行内左对齐并裁剪到固定长度（默认 128）。

直路/最近邻的判定：
- 通过 `self.filtered_quad_indices_idx`（已把 polyId 映射为索引空间）和 `torch.isin`，快速判断起止 quad 是否在直路集合中。
- 起点在直路集合 → 使用 `quad_to_next_waypoint` 找 lane 首端的 waypoint；
- 终点在直路集合 → 使用 `quad_to_prev_waypoint` 找 lane 末端的 waypoint；
- 否则走“最近邻匹配”：利用 `nearest_neighbor_tensors` 中缓存的 cross 路径片段（起点用 `remaining_quad_ids`，终点用 `path_start_to_nearest_quad_ids`），构造相应 lane 片段并批量取坐标。

三段式拼接流程（向量化）：
1) 起点 lane 段：
   - 直路：从首端 waypoint 位置到所在 lane 末尾；
   - 最近邻：从切入的 cross 路段 quad 连续到路径末尾；
2) Graph 段：`WaypointGraphGPU.batch_shortest_paths_fixed_len(start_ids, end_ids)` 返回 `[B,L]` 节点索引与 mask，再映射到 `node_xy`；
3) 终点 lane 段：
   - 直路：所在 lane 开头到末端 waypoint 位置；
   - 最近邻：从路径开头到切出 cross 路段 quad；
4) 将三段串联后，对每行进行“有效坐标左对齐”，并统一裁剪为固定长度；


## 实现原理与代码定位

关键代码位置（`simulator/goals.py`）：
- 直路集合与映射
  - `self.filtered_quad_indices_idx`: 直路 quad 的索引空间集合（构造于 `__init__`）
  - `self.quad_to_next_waypoint_*` / `self.quad_to_prev_waypoint_*`: 直路起止 quad 与 lane 首/末 waypoint 的双向映射（`__init__`）
- 最近邻匹配缓存（`__init__`）
  - 为“非直路” quad 预计算最近的 cross 路段：
    - `self.nearest_neighbor_tensors`: 包含 `remaining_quad_ids / lengths`、`path_start_to_nearest_quad_ids / lengths`、对应 cross/path/waypoint 的 ID；
    - `self.nearest_neighbor_info`: 与之等价的字典视图（向后兼容）；
- 批量最近邻查询
  - `get_nearest_neighbor_info_batch(quad_ids)`: 输入 `(N,)` 的 quad_id，张量化返回对应最近邻结构，便于在 `plan_path` 中一次性构造大批量 lane 段；
- 主流程（`plan_path`）
  1) 展平 `(B,M,1)` 起止 quad 为 `(B*M,)`；
  2) `torch.isin` 判断是否属于直路集合，分别进入四种组合分支：
     - 起点直路：用 `quad_to_next_waypoint` → lane 后缀（含 waypoint→坐标的向量化索引）
     - 终点直路：用 `quad_to_prev_waypoint` → lane 前缀（向量化索引）
     - 起/终点非直路：调用 `get_nearest_neighbor_info_batch`，用 `remaining_quad_ids`（起点）或 `path_start_to_nearest_quad_ids`（终点）批量取 quad→坐标
  3) 使用 `WaypointGraphGPU.batch_shortest_paths_fixed_len(start_ids, end_ids)` 获得 graph 段节点索引，再映射 `node_xy` 得坐标；
  4) 三段拼接：`torch.cat` 合并为 `(N,T,2)`，对每行按 mask/有效坐标做“左对齐排序”，再截断到 `Lmax=128`；
  5) 形状还原 `(B,M,Lmax,2)` 并返回。

设计细节：
- 所有集合匹配（quad↔waypoint、lane 内位置、cross 全量匹配）均使用广播+`argmax/where` 的向量化张量操作，避免 Python for 循环；
- 最近邻预处理在 `__init__` 中一次性完成，在线查询时仅做索引/切片/拼接；
- Graph 段采用“终点组”最短路径树与二进制跳转（详见本页 `WaypointGraphGPU` 小节），保证查询复杂度与 L 近似线性相关；


### 查找/工具函数
- `get_waypoint_coords(indices: torch.Tensor) -> torch.Tensor`
  - 输入: `indices (N,)`
  - 输出: `(N,2)` 对应 waypoint 的 `(x,y)` 坐标
- `get_quad_centers(quad_ids: torch.Tensor) -> torch.Tensor`
  - 输入: `(B,M)` 或 `(N,)`
  - 输出: `(B,M,2)` 或 `(N,2)` quad 中心坐标（无效为 -1）
- `get_nearest_neighbor_info_batch(quad_ids: torch.Tensor) -> dict`
  - 输入: `(N,)` 要匹配的 quad_id
  - 输出: 批量最近邻信息字典（张量化字段），含 `nearest_*`、`remaining_*`、`path_start_to_nearest_*` 等

## WaypointGraphGPU 类

### 构造: `__init__(json_path: str, device: Optional[str] = None)`
- **作用**: 将 `cross_data_processed_map_*.json` 中的路网图（节点/边）预处理为 GPU 常驻的稠密入边表与出边表，并构建“终点组”的最短路径树缓存（张量）。
- **关键成员**：
  - `incoming_src_idx/incoming_w`: `[N,max_in_deg]` 入边表
  - `outgoing_tgt_idx/outgoing_w`: `[N,max_out_deg]` 出边表
  - `node_triplets`: `[N,3]` 三元组 `(cross, road, lane)`
  - `node_xy`: `[N,2]` 节点坐标（直接索引得到路径坐标）
  - `end_dist_tensor/end_next_tensor`: `[U,N]` 每个“终点组”对应的最短距离与下一跳表
  - 三元组分组索引缓存：`triplet_unique_keys, group_starts, group_counts, nodes_sorted_by_triplet`

### `_precompute_all_end_trees_tensor()` / `_build_end_tree(end_group_id)`
- **作用**: 对所有“终点组”预先构建最短路径树（张量化 Bellman-Ford 变体），以 O(U·N·max_deg) 代价换取查询时的 O(L) 跳转。

### `batch_shortest_paths_fixed_len(start_ids, end_ids, fixed_len=100, pad_value=-1)`
- **输入**:
  - `start_ids/end_ids`: `[B,3]` 三元组 `(cross,road,lane)`
  - `fixed_len`: 输出路径固定长度 L
- **输出**:
  - `triplets`: `[B,L,3]` 三元组路径
  - `mask`: `[B,L]` 有效位置掩码
  - `node_indices`: `[B,L]` 节点索引（可直接拿 `node_xy` 取坐标）
- **实现要点**:
  - 向量化的“二进制跳转”构造（多比特 offset 叠加），将 next-next 合并以 O(logL) 步推进
  - 同时输出 mask 以支持后续拼接对齐

## 使用示例

```python
import torch
from simulator.goals import PathPlanner

planner = PathPlanner(map_path='maps/processed_map_Town01_stitched.json', device=torch.device('cuda'))

# 构造 (B=1, M=2) 的 quad_id 输入
a = torch.tensor([[10894,  2000]], dtype=torch.int32, device=planner.device).view(1, 2, 1)
b = torch.tensor([[ 5679, 12000]], dtype=torch.int32, device=planner.device).view(1, 2, 1)

path = planner.plan_path(a, b)  # (1,2,128,2)
print(path.shape)
```

## 设计要点
- 将地图与路网图预处理为可直接 GPU 张量操作的数据结构
- 直路与路口路径的混合拼接，通过三段式（lane-graph-lane）构造
- 为路网图查询做“终点组”级别的预计算，显著降低在线规划成本

## 相关链接
- [返回主页](Home)
- [Preprocessor](Preprocessor)
- [Dynamics](Dynamics)
- [Collision](Collision)
- [Configuration-Guide](Configuration-Guide)

