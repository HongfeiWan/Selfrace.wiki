# Network 模块

## 概述

`Network` 模块实现了 DDPPO 训练框架中的策略网络与值函数网络，以及统一的特征编码器。其特点：
- 完全向量化，原生支持批量 [B, M, *] 输入
- Orthogonal 参数初始化
- 两种网络形态：共享干路（SharedNetwork）与完全独立（IndependentNetwork）
- 通过配置文件 `training.network` 驱动的维度与结构

核心文件：`training/network.py`

## 配置依赖（training.network）
- `encoder_dim`: 单个编码器输出维度（默认 64）
- `simple_feature_dims`: 简单特征维度列表（长度4，分别对应 S(t), G(t), reward系数, 车辆风格）
- `permutation_feature_dims`: 排列不变特征维度列表（长度4，分别对应 road_boundary, lane_points, stop_lines, other_agents）
- `network_dim`: 主干 MLP 的隐藏维度（论文示例为 1024）
- `num_actions`: 动作数量

## 类与函数

### SimpleFeatureEncoder(nn.Module)
- **作用**: 对定长向量特征进行MLP编码
- **构造**: `__init__(input_dim, output_dim=64)`
- **前向**: `forward(x)`
  - 输入: `x [B, M, input_dim]`
  - 输出: `[B, M, output_dim]`

### PermutationInvariantEncoder(nn.Module)
- **作用**: 对集合型特征实现排列不变编码（元素级编码 + max 聚合）
- **构造**: `__init__(feature_dim, output_dim=64)`
- **前向**: `forward(x)`
  - 输入: `x [B, M, feature_dim]`
  - 输出: `[B, M, output_dim]`

### FeatureEncoder(nn.Module)
- **作用**: 统一的多源特征编码器，按配置从拼接大张量中切片
- **构造**: `__init__(config)`
  - 读取 `training.network` 中的维度配置
- **前向**: `forward(features_tensor)`
  - 输入: `features_tensor [B, M, total_input_dim]`
  - 处理: 4 个 Simple + 4 个 Permutation 编码器并拼接
  - 输出: `[B, M, total_output_dim]`，其中 `total_output_dim = 8 * encoder_dim`
- **成员**:
  - `total_input_dim`, `total_output_dim`
  - `simple_encoders`, `permutation_encoders`

### SharedNetwork(nn.Module)
- **作用**: 单一主干网络同时输出策略与值函数
- **构造**: `__init__(config)`
  - 内含 `FeatureEncoder`
  - 主干: 3 层全连接 `fc1/fc2/fc3`
  - 头部: `action_head`, `value_head`
- **前向**: `forward(features_tensor)`
  - 输入: `[B, M, total_input_dim]`
  - 输出: `action_logits [B, M, num_actions]`, `value [B, M]`

### IndependentNetwork(nn.Module)
- **作用**: 策略与值函数完全独立的两套网络
- **构造**: `__init__(config)`
  - 各自拥有 `FeatureEncoder` 与 MLP
- **接口**:
  - `forward(features_tensor, mode="both"|"policy"|"value")`
  - `forward_policy(features_tensor)` → `action_logits [B, M, num_actions]`
  - `forward_value(features_tensor)` → `value [B, M]`

### 工厂与工具
- `create_network(config, network_type="shared"|"independent")` → 实例
- `count_parameters(model)` → 可训练参数量

## 输入输出张量规范
- 统一批量格式：`[B, M, *]`
- `features_tensor` 需按照配置拼接：
  - 简单特征片段顺序：`S(t) | G(t) | reward系数 | 车辆风格`
  - 排列不变特征片段顺序：`road_boundary | lane_points | stop_lines | other_agents`
- 输出：
  - `action_logits`: `[B, M, num_actions]`
  - `value`: `[B, M]`

## 可调用的数据结构与变量
- `FeatureEncoder.total_input_dim / total_output_dim`
- `SharedNetwork.feature_encoder`, `fc1/fc2/fc3`, `action_head`, `value_head`
- `IndependentNetwork.policy_feature_encoder / value_feature_encoder`
- `IndependentNetwork.policy_network / value_network`
- 统一初始化入口：`create_network`

## 使用示例

```python
import torch, yaml, json
from types import SimpleNamespace
from training.network import create_network

with open('configs/default_config.yaml', 'r', encoding='utf-8') as f:
    cfg = json.loads(json.dumps(yaml.safe_load(f)), object_hook=lambda d: SimpleNamespace(**d))

# 使用统一网络
model = create_network(config=cfg, network_type="shared")
B, M = 32, 64
x = torch.randn(B, M, model.feature_encoder.total_input_dim, device='cuda')
action_logits, value = model(x)
print(action_logits.shape, value.shape)

# 使用独立网络（IndependentNetwork）：同时/单独前向 + 反向传播
indep = create_network(config=cfg, network_type="independent").to('cuda')
# 独立网络的输入维度可直接复用 shared 的 total_input_dim（两者相同定义方式）
x_indep = torch.randn(B, M, indep.policy_feature_encoder.total_input_dim, device='cuda')

# 1) 同时前向（策略 + 值函数）
action_logits_both, value_both = indep(x_indep, mode="both")
print(action_logits_both.shape, value_both.shape)

# 2) 仅策略网络前向
action_logits_policy = indep(x_indep, mode="policy")
print(action_logits_policy.shape)

# 3) 仅值函数网络前向
value_only = indep(x_indep, mode="value")
print(value_only.shape)

# ===== 反向传播示例 =====
# 同时前向的损失（示例：元素求和）
loss_both = action_logits_both.sum() + value_both.sum()
loss_both.backward(retain_graph=True)

# 仅策略网络的损失（示例）
loss_policy = action_logits_policy.sum()
loss_policy.backward(retain_graph=True)

# 仅值函数网络的损失（示例）
loss_value = value_only.sum()
loss_value.backward()
```

```bash
输入（拼接大张量）
features_tensor: [B, M, total_input_dim]
    ├─ 简单特征切片（按配置顺序）
    │   S(t):              [B, M, simple_feature_dims[0]]
    │   G(t):              [B, M, simple_feature_dims[1]]
    │   reward系数:        [B, M, simple_feature_dims[2]]
    │   车辆风格:          [B, M, simple_feature_dims[3]]
    │
    └─ 排列不变特征切片（按配置顺序）
        road_boundary:     [B, M, perm_feature_dims[0]]
        lane_points:       [B, M, perm_feature_dims[1]]
        stop_lines:        [B, M, perm_feature_dims[2]]
        other_agents:      [B, M, perm_feature_dims[3]]

编码阶段（FeatureEncoder）
    简单特征编码（4路 SimpleFeatureEncoder，逐路 MLP）：
        → [B, M, encoder_dim] × 4
    排列不变特征编码（4路 PermutationInvariantEncoder，元素编码+max聚合）：
        → [B, M, encoder_dim] × 4
    拼接后：
        encoded_features: [B, M, 8 * encoder_dim]

SharedNetwork（共享主干）
    encoded_features: [B, M, 8*D]
        → fc1: [B, M, network_dim]
        → fc2: [B, M, network_dim]
        → fc3: [B, M, network_dim]
        ├─ action_head → action_logits: [B, M, num_actions]
        └─ value_head  → value:        [B, M]

IndependentNetwork（独立两套网络）
    分支A：策略网络
        policy_feature_encoder(features_tensor) → [B, M, 8*D]
            → policy MLP → action_logits: [B, M, num_actions]

    分支B：值函数网络
        value_feature_encoder(features_tensor)  → [B, M, 8*D]
            → value  MLP → value:        [B, M]
```

## 相关链接
- [返回主页](Home)
- [DDPPO训练核心模块](Home#DDPPO训练核心模块)
- [DDPPO 算法实现](ddppo)
