# DDPPO 模块

## 概述

`DDPPO` 模块实现了分布式近端策略优化（Distributed Proximal Policy Optimization）的训练流程。支持单卡与多卡（DDP）两种模式，整合 `TeraflowSimulator` 环境、`IndependentNetwork` 模型、GAE优势估计与PPO更新。

核心文件：`training/ddppo.py`

## 依赖与入口
- 环境：`simulator.TeraflowSimulator`
- 网络：`training/network.py` → `create_network(network_type="independent")`
- 配置：`configs/default_config.yaml`（通过 `SimpleNamespace` 访问）
- 入口：`run_distributed_ddppo(config_dict, cuda_ranks)` 或脚本 `__main__`

## 核心函数

### gae_advantages(rewards, values, dones, gamma, gae_lambda)
- **作用**: 计算 GAE 优势与回报
- **输入**:
  - `rewards`: [T, B, M]
  - `values`:  [T+1, B, M]
  - `dones`:   [T, B, M] (0/1)
  - `gamma` (float), `gae_lambda` (float)
- **输出**:
  - `advantages`: [T, B, M]
  - `returns`:    [T, B, M] (等价于 Q(s,a))

### save_checkpoint(model, policy_optimizer, value_optimizer, step, checkpoint_dir)
- **作用**: 保存独立策略/价值网络权重与优化器状态
- **输入**: `model(IndependentNetwork|DDP)`, 优化器、`step`, `checkpoint_dir`
- **输出**: 在 `checkpoint_dir` 生成 `ckpt_step_{step}.pt`

### decompose_observation(observation, config)
- **作用**: 将环境观测拆解为网络构建需要的张量
- **输入**: `observation (B, M, total_obs_dim)`, `config`
- **输出**: `(agents_state, neighbors_local, w_lanes_local, w_boundaries_local)`

### build_network_features(agents_state, neighbors_local, w_lanes_local, w_boundaries_local, path_plan, stop_lines, reward_coef, config)
- **作用**: 根据配置将各观测部件拼接为 `features_tensor`
- **输入**: 见函数签名
- **输出**: `features_tensor (B, M, total_input_dim)`

### check_gpu_info(print_info=True, **kwargs)
- **作用**: 检查CUDA/GPU可用性并返回 ranks 列表
- **输出**: `(ok: bool, cuda_ranks: list[int])`

### _find_free_port()
- **作用**: 查找空闲TCP端口

### setup_ddp_env(rank, gpu_count, master_addr, master_port)
- **作用**: 设置 DDP 所需环境变量（Windows 使用 gloo）

### cleanup_ddp()
- **作用**: 训练结束销毁进程组

### ddppo_worker(rank, gpu_count, config_dict, master_addr, master_port, store_port)
- **作用**: 单进程/单卡或多卡下的核心训练例程
- **单卡路径**:
  1. 初始化 `device`、`IndependentNetwork`、`TeraflowSimulator`
  2. 建策略/价值优化器+调度器
  3. 迭代 `num_iterations`：
     - `reset()` 初始化 → `decompose_observation` → `build_network_features`
     - 用段长 `rollout_length` 滚动采样：
       - 策略前向 → 采样动作 → `env.step` → 缓存 `values/logp/reward/done`
     - 计算段内 GAE
     - 优势过滤与随机采样构建更新批
     - PPO 更新：策略（裁剪目标+熵），价值（MSE）
     - 学习率调度与按周期存 checkpoint
- **多卡路径（DDP）**:
  - 初始化 `TCPStore` + `dist.init_process_group`
  - 包裹 `DDP(model, device_ids=[rank])`
  - 与单卡等价的采样与更新流程（参数同步由DDP处理）

### run_distributed_ddppo(config_dict, cuda_ranks)
- **作用**: 多进程入口；设定 `CUDA_VISIBLE_DEVICES`，为每个 rank 启动 `ddppo_worker`

## 张量形状与缓存
- `states_buffer`: (T+1, B, M, S)
- `rewards_buffer/dones_buffer/values_buffer/old_log_probs_buffer`: (T, B, M)
- `features_tensor`: (B, M, total_input_dim)
- GAE返回：`advantages/returns`: (T, B, M)

## 关键超参数（training.*）
- `learning_rate`, `iteration`, `max_episode_length`, `ppo_epochs`
- `gamma`, `gae_lambda`, `clip_ratio`, `entropy_coef`, `value_loss_coef`, `max_grad_norm`
- `batch_size_per_gpu`, `rollout_length`
- `checkpoint_interval`, `checkpoint_dir`
- `advantage_filter_beta`, `advantage_filter_threshold`

## 可调用的数据结构与变量
- 训练缓冲区：`states_buffer`, `rewards_buffer`, `dones_buffer`, `values_buffer`, `old_log_probs_buffer`
- GAE生成物：`advantages`, `returns`
- 模型分支：`model.policy_network`, `model.value_network`
- 优化组件：`policy_optimizer`, `value_optimizer`, `*_scheduler`
- 分布式：`store`, `DDP(model, ...)`, `num_workers_done(PrefixStore)`

## 使用说明（最小示例）

```python
import yaml
from training.ddppo import run_distributed_ddppo, check_gpu_info

ok, ranks = check_gpu_info(print_info=False)
if not ok or not ranks:
    raise SystemExit("无可用GPU")
with open('configs/default_config.yaml', 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)
run_distributed_ddppo(cfg, ranks)
```

## 常见问题
- **Windows 多卡后端**: 使用 `gloo`；NCCL 在 Win 上不可用
- **DDP 参数访问**: 取 `model.module.*` 以访问被DDP包裹的真实网络
- **优势过滤无样本**: 本段 `cand_idx` 为空时会跳段，可适当降低阈值或增大段长
- **显存不足**: 降低 `B/M/rollout_length/batch_size_per_gpu` 或网络维度

## 优势过滤（EWMA）示意与伪代码

- **目的**: 在每个 rollout 段内，对优势的绝对值做指数滑动最大值的估计（EWMA of max |A|），并用比例阈值过滤掉过小的优势样本，减少噪声更新。
- **记号**: `A_max_ewma = beta * A_max + (1 - beta) * A_max_ewma`，阈值 `eta = advantage_filter_threshold * A_max_ewma`。

```python
# 输入：advantages: [T, B, M]
# 超参：beta (默认0.25), advantage_filter_threshold (默认0.01)
# 状态：A_max_ewma（跨段累积的滑动统计，初始为None）

A_max = torch.max(torch.abs(advantages)).item()
if A_max_ewma is None:
    A_max_ewma = A_max
else:
    A_max_ewma = beta * A_max + (1 - beta) * A_max_ewma

eta = advantage_filter_threshold * A_max_ewma
keep_mask = (torch.abs(advantages) >= eta)  # [T, B, M]
cand_idx = keep_mask.nonzero(as_tuple=False)  # 至少包含 (t,b,m)

if cand_idx.numel() == 0:
    # 本段无可用样本，直接进入下一段
    pass
else:
    # 从 cand_idx 中随机采样 batch_size_per_gpu 个样本（不足放回）
    # 组装 PPO 更新所需的 (old_logp, advantages, returns, agent_idx, features)
    # 进入策略与价值网络的优化步骤
    ...
```

- **调参建议**:
  - 提升 `advantage_filter_threshold` 会更激进地丢弃小优势，稳定但学习变慢。
  - 降低 `beta` 会让 EWMA 更接近“最大值”的短期波动，对阈值更敏感。

## 分布式训练时序（Mermaid）

```mermaid
documentation
sequenceDiagram
    autonumber
    participant Main as Main Process
    participant Store as TCPStore
    participant W0 as Worker[Rank 0]
    participant W1 as Worker[Rank 1]
    participant Sim0 as Simulator(0)
    participant Sim1 as Simulator(1)

    Main->>Main: 读取配置(default_config)
    Main->>Main: 检测GPU并获取 ranks
    Main->>Store: 启动 TCPStore(master)
    Main->>W0: spawn ddppo_worker(rank=0)
    Main->>W1: spawn ddppo_worker(rank=1)

    par 初始化
        W0->>Store: dist.init_process_group
        W1->>Store: dist.init_process_group
    and
        W0->>W0: 构建 IndependentNetwork(+DDP)
        W1->>W1: 构建 IndependentNetwork(+DDP)
    and
        W0->>Sim0: 初始化 TeraflowSimulator
        W1->>Sim1: 初始化 TeraflowSimulator
    end

    loop 迭代 k=1..K
        par 采样阶段
            W0->>Sim0: reset()/step() 滚动 rollout_length
            W0->>W0: 缓存 states/values/logp/reward/done
            W1->>Sim1: reset()/step() 滚动 rollout_length
            W1->>W1: 缓存 states/values/logp/reward/done
        end
        par 段末估计
            W0->>W0: bootstrap value_{T+1}
            W0->>W0: GAE → advantages/returns
            W1->>W1: bootstrap value_{T+1}
            W1->>W1: GAE → advantages/returns
        end
        par 优势过滤与采样
            W0->>W0: 计算 A_max, EWMA, eta 并筛样本
            W1->>W1: 计算 A_max, EWMA, eta 并筛样本
        end
        par PPO更新（DDP自动同步）
            W0->>W0: policy step(clip + entropy)
            W0->>W0: value step(MSE)
            W1->>W1: policy step(clip + entropy)
            W1->>W1: value step(MSE)
        end
        par 调度与检查点
            W0->>W0: 学习率调度器 step()
            W1->>W1: 学习率调度器 step()
            W0->>Store: 汇报 done 计数
            Note over Main: 主进程可按间隔保存checkpoint
        end
    end
```

## 相关链接
- [返回主页](Home)
- [Network](Network)
- [Simulator](Simulator)
