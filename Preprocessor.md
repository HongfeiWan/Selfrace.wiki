# Preprocessor 模块

## 概述

Preprocessor 是 Selfrace 项目中的地图预处理模块，负责将原始的CARLA地图数据转换为训练所需的格式。该模块实现了复杂的地图数据处理流程，包括道路网络构建、航点生成、路由计算等功能。

## 核心功能

- **道路网络处理**: 将CARLA的四边形路块(quads)转换为训练友好的格式
- **航点生成**: 基于CARLA航点数据生成增强的导航航点
- **路由计算**: 计算地图上所有点之间的最短路径
- **边界检测**: 生成道路边界点用于碰撞检测
- **交叉路口识别**: 自动识别和标记重要的交叉路口节点

## 主要函数

### 核心处理函数

#### `preprocess_map(stage1_data_path, output_path)`
**功能**: 主处理函数，执行完整的地图预处理流程

**参数**:
- `stage1_data_path` (str): 输入的Stage1数据文件路径
- `output_path` (str): 输出处理后的地图文件路径

**处理流程**:
1. 加载原始CARLA地图数据
2. 构建3D空间网格索引
3. 生成道路边界点(OOB points)
4. 构建道路连通图
5. 识别交叉路口节点
6. 计算路由数据
7. 增强CARLA航点数据
8. 降采样航点
9. 建立关联映射
10. 保存最终处理结果

**输出**: 完整的处理后地图JSON文件

### 几何计算函数

#### `get_quad_center_3d(vertices)`
**功能**: 计算四边形的3D中心点

**参数**:
- `vertices`: 包含4个顶点坐标的列表

**返回**: `numpy.ndarray` - 中心点的3D坐标 [x, y, z]

#### `is_point_in_quad_2d(point_2d, quad_vertices_2d)`
**功能**: 判断2D点是否在四边形内部

**参数**:
- `point_2d`: 待判断的2D点坐标
- `quad_vertices_2d`: 四边形顶点坐标列表

**返回**: `bool` - 点是否在四边形内部

### 空间索引类

#### `SpatialGrid3D` 类
**功能**: 3D空间网格索引，用于快速查找包含指定点的四边形

**主要方法**:
- `__init__(quads, cell_size, name)`: 初始化网格索引
- `get_candidates(point_2d)`: 获取可能包含指定点的四边形ID列表

#### `PointIndexGrid` 类
**功能**: 点索引网格，用于快速查找指定半径内的点

**主要方法**:
- `__init__(points, cell_size, name)`: 初始化点索引网格
- `get_nearby_ids(point_2d, radius)`: 获取指定半径内的点ID列表

### 数据生成函数

#### `generate_oob_points(quads, grid, quads_by_id)`
**功能**: 生成道路边界点(OOB points)

**参数**:
- `quads`: 四边形路块列表
- `grid`: 空间网格索引
- `quads_by_id`: 按ID索引的四边形字典

**返回**: `list` - 边界点列表，每个点包含x, y, z坐标

**算法**: 在每个四边形的边缘中点向外偏移生成边界点

#### `build_connectivity_graph_3d(quads, quads_by_id, grid, quad_centers_3d)`
**功能**: 构建3D道路连通图

**参数**:
- `quads`: 四边形路块列表
- `quads_by_id`: 按ID索引的四边形字典
- `grid`: 空间网格索引
- `quad_centers_3d`: 四边形中心点字典

**返回**: `defaultdict` - 图的邻接表表示

**算法**: 
1. 连接同一车道内相邻的四边形
2. 在交叉路口附近连接不同车道的四边形

#### `find_junction_nodes(graph, quads_by_id)`
**功能**: 识别交叉路口节点

**参数**:
- `graph`: 道路连通图
- `quads_by_id`: 按ID索引的四边形字典

**返回**: `tuple` - (final_pois, candidate_pois)
- `final_pois`: 最终的路口节点ID列表
- `candidate_pois`: 所有候选路口节点集合

### 路由计算函数

#### `run_dijkstra(graph, start_node)`
**功能**: 执行Dijkstra最短路径算法

**参数**:
- `graph`: 图的邻接表表示
- `start_node`: 起始节点ID

**返回**: `dict` - 从起始节点到所有其他节点的最短距离

#### `calculate_all_routing_data_parallel(graph, points_of_interest)`
**功能**: 并行计算所有兴趣点之间的路由数据

**参数**:
- `graph`: 道路连通图
- `points_of_interest`: 兴趣点ID列表

**返回**: `dict` - 路由数据字典，键为起始节点ID，值为距离字典

### 航点处理函数

#### `enhance_w_lanes_from_carla(driving_waypoints, routing_data, points_of_interest, grid, quads_by_id)`
**功能**: 基于CARLA航点数据生成增强的导航航点

**参数**:
- `driving_waypoints`: 原始CARLA航点数据
- `routing_data`: 路由数据
- `points_of_interest`: 兴趣点列表
- `grid`: 空间网格索引
- `quads_by_id`: 按ID索引的四边形字典

**返回**: `list` - 增强的航点列表

**增强内容**:
- 添加方向向量
- 添加路由信息
- 添加四边形关联信息
- 保留原始CARLA信息

#### `downsample_w_lane_waypoints(waypoints, long_thresh)`
**功能**: 对航点进行降采样

**参数**:
- `waypoints`: 航点列表
- `long_thresh`: 纵向采样阈值(米)

**返回**: `list` - 降采样后的航点列表

**算法**:
1. 删除交叉路口内部的航点
2. 在非交叉路口路段上按阈值采样
3. 强制保留每个路段的第一个和最后一个航点

### 关联映射函数

#### `associate_quads_to_points_parallel(quads, quad_centers_3d, global_points, grid_name, radius_key)`
**功能**: 并行建立四边形与点的关联映射

**参数**:
- `quads`: 四边形列表
- `quad_centers_3d`: 四边形中心点字典
- `global_points`: 全局点列表
- `grid_name`: 网格名称
- `radius_key`: 关联半径配置键

**返回**: `dict` - 四边形ID到点ID列表的映射

#### `associate_quads_to_adjacent_waypoints(quads, waypoints)`
**功能**: 为每个路块计算前后方向的航点映射

**参数**:
- `quads`: 四边形列表
- `waypoints`: 航点列表

**返回**: `tuple` - (quad_to_next_waypoint, quad_to_prev_waypoint)
- `quad_to_next_waypoint`: 四边形到前方航点的映射
- `quad_to_prev_waypoint`: 四边形到后方航点的映射

## 配置参数

模块使用全局配置字典 `CONFIG`，主要参数包括：

```python
CONFIG = {
    "CELL_SIZE": 20.0,                   # 3D空间网格大小
    "OOB_NUDGE_DISTANCE": 0.1,           # 边界点偏移距离
    "JUNCTION_CONNECT_RADIUS": 5.0,      # 交叉路口连接半径
    "W_LANE_SAMPLE_DISTANCE": 40.0,      # 航点采样距离
    "W_LANE_ASSOCIATION_RADIUS": 250.0,    # 航点关联半径
    "W_BOUNDARY_ASSOCIATION_RADIUS": 15.0, # 边界关联半径
    "PARALLEL_LANE_DOT_THRESHOLD": 0.9,    # 平行车道判断阈值
    "JUNCTION_LANE_THRESHOLD": 3,          # 交叉路口车道数阈值
    "W_LANE_DOWNSAMPLE_LONGITUDINAL_THRESHOLD": 40, # 纵向降采样阈值
}
```
## 输出文件结构
```bash
    map_name
    quads		#一小块路面
    polyId	#每个quad的唯一标识符
    vertices	#(含4组x,y,z)，顶点按逆时针顺序排列：右前、左前、左后、右后
        x
        y
        z
    road_id	#道路的唯一标识符，用于标识quad属于哪条道路，在可视化时可用于区分不同道路
    lane_id	#与road_id一起使用可以唯一确定一个车道
    q			#表示quad在车道上的位置坐标，q_coordinate = (wp1.s + wp2.s) / 2.0
                #s坐标是CARLA模拟器中的Frenet坐标系中的纵向坐标
                #q取两个相邻航点s坐标的平均值，表示quad在这两个航点之间的位置
    w_boundary_ids	#这些点用于定义这个quad的边界，是oob_points子集
                        #可以读到一片范围内的
    w_lane_ids		#与quad关联的车道航点（waypoint lane）的ID列表,是global_w_lane_waypoints子集
                        #用于标识与该quad相关的车道中心线点
    traffic_controls	#交通相关信息，易于理解。
    traffic_light_id
    traffic_light_location
    stop_line_waypoints
        location
        rotation
        pitch
        yaw
        roll
    oob_points				#用于定义道路的边界，是边界点总集合，若干个x,y,z点集
    x
    y
    z
    global_w_lane_waypoints	#这是地图上所有车道的中心线航点集合，若干个，离散
    x
    y
    z
    direction				#航点的方向向量，表示车道在该点的前进方向
    routing				#从该航点到各个兴趣点（POI）的距离信息
        dist_to_8
        dist_to_102
        dist_to_155
        dist_to_174
        dist_to_254
        dist_to_396
        dist_to_512
        dist_to_607
        dist_to_930
        dist_to_948
        dist_to_2339
        dist_to_6165
    poly_id
    carla_waypoint_info
        id					#一个巨长的id
        road_id
        lane_id
        s					#waypoint沿着lane的方向的位置信息
        is_junction
    next_poi_id
    dist_to_next_poi
    prev_poi_id
    dist_to_prev_poi
    waypoint_id			#每个航点的唯一标识符
    routing_data			#存储了地图上所有航点之间的路由信息、用于计算最短路径和导航
    points_of_interest		#道路连接点、重要的导航参考点|道路复杂的位置
    #"points_of_interest": [509, 5, 6165, 177, 102, 155, 2339, 254, 951, 396, 930, 607]}
    quad_to_next_waypoint	#为每个路块计算其路径上前、后两个方向的第一个w_lane航点的ID。
    quad_to_prev_waypoint
```
处理后的地图文件包含以下主要部分：

### 基本信息
- `map_name`: 地图名称

### 道路网络 (quads)
每个四边形包含：
- `polyId`: 唯一标识符
- `vertices`: 4个顶点坐标 (x, y, z)，按逆时针排列
- `road_id`: 道路ID
- `lane_id`: 车道ID
- `q`: 在车道上的位置坐标
- `w_boundary_ids`: 关联的边界点ID列表
- `w_lane_ids`: 关联的航点ID列表

### 交通控制 (traffic_controls)
- `traffic_light_id`: 交通灯ID
- `traffic_light_location`: 交通灯位置
- `stop_line_waypoints`: 停止线航点信息

### 边界点 (oob_points)
- 道路边界点集合，每个点包含 x, y, z 坐标

### 航点 (global_w_lane_waypoints)
每个航点包含：
- `x, y, z`: 3D坐标
- `direction`: 方向向量
- `routing`: 到各兴趣点的距离
- `poly_id`: 所属四边形ID
- `carla_waypoint_info`: 原始CARLA信息
- `next_poi_id`, `dist_to_next_poi`: 下一个兴趣点信息
- `prev_poi_id`, `dist_to_prev_poi`: 上一个兴趣点信息
- `waypoint_id`: 航点唯一ID

### 路由数据 (routing_data)
- 存储所有节点间的最短路径距离

### 兴趣点 (points_of_interest)
- 重要的导航参考点ID列表

### 映射表
- `quad_to_next_waypoint`: 四边形到前方航点的映射
- `quad_to_prev_waypoint`: 四边形到后方航点的映射



## 使用示例

```python
# 基本使用
from preprocessor import preprocess_map

# 处理地图
preprocess_map(
    stage1_data_path="maps/carla_map_data_Town03_stitched.json",
    output_path="maps/processed_map_Town03.json"
)

# 直接运行脚本
# python maps/preprocessor.py
```

## 性能优化

- **并行处理**: 使用多进程并行计算路由数据
- **空间索引**: 使用网格索引加速空间查询
- **批量操作**: 支持批量处理大量数据
- **内存优化**: 合理的数据结构和算法设计

## 相关链接

- [返回主页](Home)
- [RandomizeComponents](RandomizeComponents)
- [RoadNetwork](RoadNetwork)
- [配置指南](Configuration-Guide)
