# SpatialHash 模块

## 概述

`SpatialHash` 提供统一的 GPU 批量空间哈希，用于高效查询几何体：
- 静态几何体索引（道路多边形/quad 的 AABB）
- 动态物体临近对查询（用于碰撞检测宽阶段）

核心文件：`utils/spatial_hash.py`

## 初始化

### 构造: `__init__(cell_size: float, min_bounds: torch.Tensor, max_bounds: torch.Tensor, device: torch.device)`
- **参数**:
  - `cell_size` (float): 网格单元尺寸（米）
  - `min_bounds` (Tensor[2]): 网格左下角坐标
  - `max_bounds` (Tensor[2]): 网格右上角坐标
  - `device` (torch.device): 设备
- **内部**:
  - `grid_size`: `(nx, ny)` 网格尺寸；`grid_total_cells = nx*ny`
  - 初始化静态索引存储：`static_sorted_items`, `static_cell_starts`

## 核心方法

### `get_cell_idx(points: torch.Tensor) -> torch.Tensor`
- **作用**: 批量将世界坐标转换为网格单元索引
- **输入**: `points` (N, 2)
- **输出**: `(N, 2)` 整数索引（已夹取到网格范围）

### `build_static_index(static_items_bounds: torch.Tensor) -> None`
- **作用**: 为静态几何体（AABB）构建持久索引
- **输入**: `(num_items, 2, 2)` → (min, max)
- **实现**:
  - 逐 item 生成其覆盖 cell 的 `(item_id, cell_id)` 对（一次性构建）
  - 按 `cell_id` 排序并构建 `static_cell_starts` 前缀和
- **输出**: 内部更新 `static_sorted_items`, `static_cell_starts`

### `query_points(points: torch.Tensor) -> torch.Tensor`
- **作用**: 批量点查找候选静态几何体
- **输入**: `points` (N, 2)
- **输出**: `(K, 2)` → `(point_idx, item_idx)` 候选对
- **实现要点**:
  - 基于 `get_cell_idx` 定位点所在 cell
  - 用 `static_cell_starts` 取出候选 `item_idx`，返回与点索引的配对

### `query_dynamic_pairs(B: int, M: int, active_mask: torch.Tensor, verts_t0: torch.Tensor, verts_t1: torch.Tensor, max_neighbors: int, debug: bool = False, debug_env_idx: int = 0) -> Tuple[torch.Tensor, Optional[Dict]]`
- **作用**: 批量动态物体的临近对查询（宽阶段）
- **输入**:
  - `B`: 批量环境数；`M`: 每环境物体数
  - `active_mask`: (B, M) 有效掩码
  - `verts_t0/verts_t1`: (B, M, 4, 2) t0/t1 矩形顶点（AABB/OBB皆可）
  - `max_neighbors`: 上限 K
  - `debug`, `debug_env_idx`: 调试输出所用
- **输出**:
  - `candidate_pairs`: (B, M, K) 每个物体的 K 个候选邻居索引（无效为 -1）
  - `debug_info`（可选）: 如 `{'occupied_cell_ids': ...}`
- **流程要点**:
  1) 合并 t0/t1 顶点，求每物体 AABB → min/max grid idx
  2) 构造每物体覆盖 cell 的占用条目 `(batch, agent, cell)` 并按 `(batch, cell)` 分组
  3) 对每分组生成无序对 (i<j)，再去重与去自配对
  4) 生成有向邻接（i→j & j→i），对每 (batch, src) 选前 K 个

## 成员变量（可调用的数据结构）
- `cell_size`: 单元尺寸
- `min_bounds`, `max_bounds`: 网格包围盒
- `device`: 设备
- `grid_size`: 网格尺寸 `(nx, ny)`
- `grid_total_cells`: 单元总数
- `static_sorted_items`: 按 cell 排序的静态 item id 列
- `static_cell_starts`: 每 cell 的前缀开始索引（长度 `grid_total_cells+1`）

## 使用示例

```python
import torch
from utils.spatial_hash import SpatialHash

# 网格范围（示例）
min_bounds = torch.tensor([-5000.0, -5000.0], device='cuda')
max_bounds = torch.tensor([ 5000.0,  5000.0], device='cuda')
sh = SpatialHash(cell_size=5.0, min_bounds=min_bounds, max_bounds=max_bounds, device=torch.device('cuda'))

# 静态索引：传入 AABB (num_items,2,2)
static_bounds = torch.tensor([[[0.0, 0.0],[10.0, 10.0]]], device=sh.device)
sh.build_static_index(static_bounds)

# 点查询：返回 (point_idx, item_idx)
points = torch.tensor([[2.0, 2.0],[20.0, 20.0]], device=sh.device)
pairs = sh.query_points(points)
print(pairs)
```

## 相关链接
- [返回主页](Home)
- [RoadNetwork](RoadNetwork)
- [OffroadChecker](OffroadChecker)
- [Collision](Collision)
- [Simulator](Simulator)
