# 可持续海洋智能自主监测与动态节能路径规划系统

面向无人监测艇（USV）的多源海洋环境感知、栅格化状态空间建模与动态节能路径规划仿真系统。针对近海强剪切洋流、双涡旋流场、移动渔船动态障碍物与局部水质异常区，构建了五步闭环自主导航架构，并与传统几何最短路径 A* 及纯能耗消融模型进行同场景配对对比验证。

---

## 核心特性

1. **多源传感器清洗与状态估计 (`src/preprocessing.py`)**
   - 滑动窗口中值滤波结合基于局部 MAD 的鲁棒 $3\sigma$ 准则剔除脉冲野值。
   - 一维运动学卡尔曼滤波器同步估计平滑位置与速度。
2. **$200 \times 200 \times 4$ 栅格化状态空间建模 (`src/state_space.py`)**
   - 覆盖 $10\ \text{km} \times 10\ \text{km}$ 海域（空间分辨率 $50\ \text{m/格}$），四通道编码 $[O, u, v, Q]$（障碍物、东/北向洋流分量、水质异常权重）。
   - 双线性插值重采样慢变海洋背景场，局部 $30 \times 30$ 滚动窗口结合欧氏距离变换（EDT）实时刷新 $100\ \text{m}$ 安全膨胀区。
3. **流体力学能耗与多目标代价模型 (`src/cost_model.py`)**
   - 基于对水相对速度三次方推进能耗模型 $E_{\text{prop}} = k_d \|\vec{v}_g - \vec{v}_c\|^3 \Delta t$，融合时间效率、转向平滑度与水质异常区顺路监测激励。
4. **航向增广改进 A* 与轨迹平滑 (`src/planner.py`)**
   - 航向增广 3D 搜索状态 $(r, c, a_{\text{prev}})$ 与严格可采纳启发下界（$h(n) \le h^*(n)$）。
   - 支持局部 $30 \times 30 \rightarrow 60 \times 60 \rightarrow$ 全局重规划 $\rightarrow$ 原地安全悬停的四级容错闭环避障。
   - 集成 **Line-of-Sight（视线剪枝）** 与 **碰撞检测保护的 Cubic Spline（三次样条）** 后处理平滑模块。
5. **动态蒙特卡洛仿真与统计评估 (`src/simulator.py`, `src/visualization.py`)**
   - 支持随机岛礁、双涡旋强剪切洋流、水质异常热点及 $3\text{--}12$ 艘动态渔船交叉场景的三方配对评估与配对 $t$ 检验 / Wilcoxon 检验。

---

## 目录结构

```text
marine_autonomous_monitoring/
├── marine_autonomous_monitoring.py  # 一键运行全流程入口脚本
├── main.py                          # 主仿真流程与统计输出模块
├── requirements.txt                 # Python 依赖清单
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── preprocessing.py             # 传感器野值剔除与一维卡尔曼滤波
│   ├── state_space.py               # 200x200x4 状态张量与局部 EDT 膨胀
│   ├── cost_model.py                # 8 邻域状态转移与流体力学能耗模型
│   ├── planner.py                   # 改进 A*、滚动窗口重规划与 LOS+样条平滑
│   ├── simulator.py                 # 闭环仿真器、场景生成与蒙特卡洛评估
│   └── visualization.py             # 轨迹与统计分布可视化绘图
├── tests/
│   └── test_pipeline.py             # pytest 单元测试（收敛性/可采纳性/无碰撞）
└── outputs/
    ├── trajectory_comparison.png    # 典型场景流场、障碍物与轨迹对比图
    └── benchmark_stats.png          # 蒙特卡洛代价箱线图与重规划耗时分布
```

---

## 快速开始

### 1. 安装依赖

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 运行全流程仿真与可视化生成

```bash
python marine_autonomous_monitoring.py
```

### 3. 运行单元测试

```bash
pytest -v
```

---

## 实验结果摘要

在 50 组随机动态多船交叉场景（三方均有效完成 40 组，全程 **0 碰撞**）中的配对对比结果：

| 算法模型 | 综合代价均值 ± 标准差 | 降本幅度 | 推进能耗 (kJ) | 航程 (m) / 增幅 | 急转弯 (>45°) 次数 | 总碰撞次数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 传统几何最短路径 A* (Baseline) | 217.51 ± 77.96 | +0.00% | 941.2 ± 424.2 | 11910.7 (+0.00%) | 0.05 | 0 |
| 纯能耗消融 A* (无转向/时间惩罚) | 162.53 ± 45.93 | +25.28% | 587.7 ± 228.9 | 14524.6 (+21.95%) | 0.05 | 0 |
| **完整改进 A* (Proposed)** | **160.77 ± 44.85** | **+26.09%** | 594.6 ± 231.4 | 13838.1 (+16.18%) | **0.00** | **0** |

* **统计显著性**：相比传统几何 A*，完整改进 A* 综合能耗成本平均降低 **23.29%**（配对 $t$ 检验 $p = 1.60 \times 10^{-11}$，Wilcoxon 检验 $p = 1.82 \times 10^{-12}$）。
* **路径平滑效果（典型场景 `Seed=0`）**：经 LOS + Cubic Spline 后处理，航程由 `14010.4 m` 优化至 `12420.5 m`，最大曲率由 `0.01497 m^-1` 降至 `0.00018 m^-1`。

### 轨迹对比与统计分布

![Trajectory Comparison](outputs/trajectory_comparison.png)

![Benchmark Statistics](outputs/benchmark_stats.png)
