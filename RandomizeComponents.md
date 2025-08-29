# RandomizeComponents 模块

## 概述

RandomizeComponents 是 Selfrace 项目中的随机参数采样模块，负责为仿真环境中的车辆和智能体生成各种随机参数。该模块包含三个主要的采样器类：DrivingStyleSampler、RewardParameterSampler 和 VehicleParameterSampler，分别用于采样车辆行驶风格、奖励计算参数和车辆物理参数。

## 模块特性

- **批量采样**: 支持高效的批量参数生成
- **GPU加速**: 所有采样器都支持GPU加速计算
- **约束条件**: 自动应用物理约束，确保参数合理性
- **配置驱动**: 支持从YAML配置文件加载参数范围
- **混合分布**: 实现复杂的混合均匀分布采样

## 核心类

### DrivingStyleSampler 类

**功能**: 车辆行驶风格抽样器，从混合均匀分布中采样车辆控制参数

**说明**: 从混合均匀分布 X(a) = 0.5U(a-1,1) + 0.5U(1,a) 中采样 Cthrottle、Csteer 和 Cacc，其中 a > 1，用于生成不同的车辆行驶风格。

Cthrottle 范围: [0.250, 1.250]

Csteer 范围: [0.250, 1.250]

Cacc 范围: [0.500, 1.500]

Cvel 范围: [0.500, 1.500]

#### 主要方法

##### `__init__(device: torch.device = None)`
初始化行驶风格抽样器
- **参数**: `device` (torch.device) - 计算设备，默认为 'cuda'
- **说明**: 设置计算设备，用于后续的张量操作

##### `sample_mixed_uniform(a: float, size: int = 1) -> torch.Tensor`
从混合均匀分布中采样
- **参数**: 
  - `a` (float) - 混合均匀分布参数，必须大于1
  - `size` (int) - 采样数量，默认为1
- **返回**: `torch.Tensor` - 采样的值，形状为 (size,)
- **算法**: 50%概率从U(a-1,1)采样，50%概率从U(1,a)采样

##### `sample_driving_style(size: int = 1) -> Tuple[torch.Tensor, torch.Tensor]`
采样车辆行驶风格参数 Cthrottle 和 Csteer
- **参数**: `size` (int) - 采样数量，默认为1
- **返回**: `Tuple[torch.Tensor, torch.Tensor]` - (Cthrottle, Csteer) 参数对
- **说明**: 从 X(1.25) 分布采样

##### `sample_driving_Cacc(size: int = 1) -> torch.Tensor`
采样车辆行驶风格参数 Cacc
- **参数**: `size` (int) - 采样数量，默认为1
- **返回**: `torch.Tensor` - Cacc 参数
- **说明**: 从 X(1.5) 分布采样

##### `sample_driving_Cvel(size: int = 1) -> torch.Tensor`
采样车辆行驶风格参数 Cvel
- **参数**: `size` (int) - 采样数量，默认为1
- **返回**: `torch.Tensor` - Cvel 参数
- **说明**: 从 X(1.5) 分布采样

##### `get_distribution_info(a: float) -> Dict`
获取分布信息
- **参数**: `a` (float) - 混合均匀分布参数
- **返回**: `Dict` - 包含分布参数的字典
- **内容**: a, distribution, support, expected_value

### RewardParameterSampler 类

**功能**: 奖励参数采样器，用于从各种分布中采样奖励计算所需的参数

**说明**: 该类负责管理所有与奖励计算相关的随机参数采样，支持从配置文件中加载参数范围。

![DrivingStyleSampler](https://github.com/HongfeiWan/Selfrace/blob/main/images/reward_parameter_distributions.png)

#### 主要方法

##### `__init__(config: Dict, device: torch.device)`
初始化奖励参数采样器
- **参数**: 
  - `config` (Dict) - 包含奖励参数的配置字典
  - `device` (torch.device) - 计算设备
- **说明**: 从配置中加载所有参数范围，初始化采样器

##### `sample_all_parameters(self, B: int = 1, M: int = 1) -> torch.Tensor`
批量采样所有参数并返回张量
- **参数**: 
  - `B` (int) - 批量大小，默认为1
  - `M` (int) - 智能体数，默认为1
- **返回**: `torch.Tensor` - 形状为 (B, M, 10) 的reward系数张量
- **参数包括**: delta_goal, collision_alpha, boundary_alpha, comfort_alpha, l_align_alpha, vel_align_alpha, l_center_alpha, center_bias_alpha, reverse_alpha, stop_line_alpha

##### 其他采样方法
- `sample_delta_goal()` - 目标距离阈值
- `sample_collision_alpha()` - 碰撞惩罚权重
- `sample_boundary_alpha()` - 边界惩罚权重
- `sample_comfort_alpha()` - 舒适度惩罚权重
- `sample_l_align_alpha()` - 车道对齐权重
- `sample_vel_align_alpha()` - 速度对齐权重
- `sample_l_center_alpha()` - 车道中心对齐权重
- `sample_center_bias_alpha()` - 中心偏置参数
- `sample_reverse_alpha()` - 倒车惩罚权重
- `sample_stop_line_alpha()` - 停止线惩罚权重

### VehicleParameterSampler 类

**功能**: 批量车辆参数采样器，用于world_init中多辆车的批量采样

**说明**: 支持批量采样车辆长度、宽度和轴距，并应用约束条件，确保车辆参数的物理合理性。

![DrivingStyleSampler](https://github.com/HongfeiWan/Selfrace/blob/main/images/vehicle_parameter_distributions.png)

#### 主要方法

##### `__init__(config: Dict, device: torch.device)`
初始化车辆参数采样器
- **参数**: 
  - `config` (Dict) - 包含车辆参数的配置字典
  - `device` (torch.device) - 计算设备
- **说明**: 从配置中加载车辆参数的边界值，设置轴距比例

##### `sample_batch_vehicle_parameters(batch_size: int) -> Dict[str, torch.Tensor]`
批量采样车辆参数
- **参数**: `batch_size` (int) - 批量大小，即要采样的车辆数量
- **返回**: `Dict[str, torch.Tensor]` - 包含车辆参数的字典
- **算法**:
  1. 从配置范围均匀采样车辆长度
  2. 从配置范围均匀采样车辆宽度
  3. 应用宽度约束 `width = min(width, length)`
  4. 计算轴距 `wheelbase = length * 0.6`

##### `sample_single_vehicle_parameters() -> Dict[str, torch.Tensor]`
采样单个车辆参数
- **返回**: `Dict[str, torch.Tensor]` - 包含单个车辆参数的字典
- **说明**: 调用批量采样函数，返回单个车辆的参数

##### `get_vehicle_bounds() -> Dict[str, torch.Tensor]`
获取车辆参数的边界值
- **返回**: `Dict[str, torch.Tensor]` - 包含边界值的字典
- **内容**: length_min, length_max, width_min, width_max, wheelbase_ratio

## 辅助函数

### `load_config_from_yaml(config_path: str) -> dict`
从YAML文件加载配置
- **参数**: `config_path` (str) - 配置文件路径
- **返回**: `dict` - 配置字典
- **说明**: 支持错误处理，如果文件不存在或解析失败，返回空字典

## 测试功能

模块包含完整的测试功能，可以独立运行：

### `test_reward_parameter_sampler()`
测试 RewardParameterSampler 类的参数采样功能
- **测试内容**: 批量参数采样、参数范围验证、分布统计信息、可视化分布图、均匀分布验证
- **输出**: 控制台统计信息和分布图 'reward_parameter_distributions.png'

### `test_driving_style_sampler()`
测试 DrivingStyleSampler 类的参数采样功能
- **测试内容**: 混合均匀分布采样、行驶风格参数采样、分布信息获取、参数范围验证
- **输出**: 控制台统计信息

### `test_vehicle_parameter_sampler()`
测试 VehicleParameterSampler 类的参数采样功能
- **测试内容**: 批量车辆参数采样、约束条件验证、参数统计信息、分布可视化、边界值测试
- **输出**: 控制台统计信息、分布图 'vehicle_parameter_distributions.png'、约束条件验证结果

## 配置参数

模块支持从YAML配置文件加载参数，主要配置项包括：

### 车辆参数配置 (dynamics)
- `vehicle_length_min/max`: 车辆长度范围
- `vehicle_width_min/max`: 车辆宽度范围

### 奖励参数配置 (reward)
- `delta_goal_min/max`: 目标距离阈值范围
- `collision_alpha_min/max`: 碰撞惩罚权重范围
- `boundary_alpha_min/max`: 边界惩罚权重范围
- `comfort_alpha_min/max`: 舒适度惩罚权重范围
- `l_align_alpha_min/max`: 车道对齐权重范围
- `vel_align_alpha_min/max`: 速度对齐权重范围
- `l_center_alpha_min/max`: 车道中心对齐权重范围
- `center_bias_alpha_min/max`: 中心偏置参数范围
- `reverse_alpha_min/max`: 倒车惩罚权重范围
- `stop_line_alpha_min/max`: 停止线惩罚权重范围

## 使用示例

```python
import torch
from randomize_components import DrivingStyleSampler, RewardParameterSampler, VehicleParameterSampler

# 初始化采样器
device = torch.device('cuda')
config = load_config_from_yaml('config.yaml')

# 行驶风格采样
style_sampler = DrivingStyleSampler(device)
c_throttle, c_steer = style_sampler.sample_driving_style(100)

# 奖励参数采样
reward_sampler = RewardParameterSampler(config, device)
reward_params = reward_sampler.sample_all_parameters(B=10, M=5)  # 批量采样

# 车辆参数采样
vehicle_sampler = VehicleParameterSampler(config, device)
vehicle_params = vehicle_sampler.sample_batch_vehicle_parameters(50)
```

## 运行测试

要运行模块测试，直接执行：
```bash
cd simulator
python randomize_components.py
```
当前默认运行 `test_driving_style_sampler()` 测试。要运行其他测试，需要取消注释相应的测试函数调用。

## 相关链接

- [返回主页](Home)
- [API参考](API-Reference)
- [配置指南](Configuration-Guide)
- [测试指南](Testing-Guide)
