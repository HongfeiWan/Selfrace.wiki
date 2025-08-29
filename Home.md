欢迎来到Selfrace自动驾驶项目的Wiki文档！

## 项目概述

Selfrace是一个基于深度强化学习的自动驾驶系统，专注于多智能体协同驾驶和高效的仿真环境。本项目实现了完整的自动驾驶训练框架，包括环境仿真、奖励计算、观测生成等核心模块。

## 核心特性

- **多智能体协同**: 支持大规模多智能体同时训练
- **GPU加速**: 完全基于PyTorch的GPU并行计算
- **模块化设计**: 清晰的模块分离，易于扩展和维护
- **真实仿真**: 基于CARLA地图数据的真实道路网络
- **高效奖励**: 复杂的奖励函数设计，促进安全驾驶
- **高效导航**: 可以快速为大批智能体添加导航信息
- **观测随机**: 通过对观测进行随机化采样增加鲁棒性

## 快速导航

### Selfrace模拟器核心模块
- [Preprocessor](Preprocessor) - 地图预处理模块
- [RandomizeComponents](RandomizeComponents) - 随机参数采样模块
- [RoadNetwork](RoadNetwork) - 道路网络管理模块
- [SpatialHash](SpatialHash) - GPU批量空间哈希索引
- [Simulator](Simulator) - 批量环境与主循环模块
- [WorldInitializer](WorldInitializer) - 批量世界状态初始化模块
- [RewardCalculator](RewardCalculator) - 奖励计算模块
- [OffroadChecker](OffroadChecker) - 离路检测模块
- [Dynamics](Dynamics) - 车辆动力学与离散动作模块
- [Goals](Goals) - 路径规划模块
- [Collision](Collision) - 碰撞检测模块
- [Observation](Observation) - 观测生成模块

### DDPPO训练核心模块
- [Network](Network) - 策略/值函数网络与特征编码
- [DDPPO](DDPPO) - 分布式PPO训练框架与流程
   
   
### 开发指南
- [API参考](API-Reference) - 详细的API文档
- [配置指南](Configuration-Guide) - default_config配置文件说明
- [测试指南](Testing-Guide) - 模块测试方法
- [部署指南](Deployment-Guide) - 系统部署说明

### 技术文档
- [算法原理](Algorithm-Principles) - 核心算法详解
- [性能优化](Performance-Optimization) - 性能调优指南
- [故障排除](Troubleshooting) - 常见问题解决

## 开始使用

1. 查看[安装指南](Installation-Guide)了解环境配置
2. 阅读[快速开始](Quick-Start)进行首次运行
3. 参考[示例代码](Examples)学习使用方法

## 贡献指南

我们欢迎社区贡献！请查看[贡献指南](Contributing-Guide)了解如何参与项目开发。

## 许可证

本项目采用MIT许可证，详见[LICENSE](https://github.com/HongfeiWan/Selfrace/blob/main/LICENSE)文件。

---

*最后更新时间: 2025年*
