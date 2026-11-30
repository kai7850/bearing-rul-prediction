# bearing-rul-prediction · 基于振动特征的轴承剩余寿命预测

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange)
![Protocol](https://img.shields.io/badge/CV-Leave--One--Bearing--Out-blueviolet)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

面向**预测性维护 (PHM)** 的轴承剩余寿命 (RUL) 回归项目：从原始振动信号提取时域 / 频域 / 包络域共 17 个特征，用随机森林预测剩余寿命，并对比「逐轴承健康基线归一化」对跨轴承泛化能力的提升。

全流程可复现：数据由固定种子仿真生成，一条命令即可从零跑出指标和图表。

---

## 结果

严格 **Leave-One-Bearing-Out**（每次留出 1 个轴承的全部 200 帧）交叉验证，8 折平均：

| 模型 | MAE (h) | RMSE (h) | R² |
| --- | ---: | ---: | ---: |
| Ridge 回归（基线） | 13.814 | 17.144 | 0.6508 |
| 随机森林 | 12.216 | 16.413 | 0.6800 |
| 随机森林 + 健康基线归一化 | **11.236** | **15.054** | **0.7308** |

> 结论：跨轴承场景下，个体本底振动差异是主要误差来源；用每个轴承自身早期无标签数据做标准化，把 R² 从 0.68 提到 0.73，且**不引入标签泄漏**。

![退化特征演化](results/fig_degradation.png)

![LOSO 预测结果](results/fig_predictions.png)

![特征重要性 Top-10](results/fig_feature_importance.png)

特征重要性前五：`rms (0.382)`、`std (0.347)`、`env_bpfo_1x (0.052)`、`spectral_std (0.041)`、`env_bpfo_2x (0.021)`。幅值类特征主导，包络谱故障频率特征提供补充信息。

## 方法

```
原始振动信号 (12 kHz × 2048 点/帧)
        │
        ├─ 时域：RMS / 峭度 / 峰值因子 / 波形·裕度·脉冲因子 …
        ├─ 频域：谱质心 / 谱散度 / 三段频带能量占比
        └─ 包络域：Hilbert 解调 → BPFO 及 2×、3× 倍频能量占比
        │
   17 维特征向量 / 帧
        │
   [可选] 逐轴承健康基线归一化 (前 20 帧均值/标准差)
        │
   Ridge / RandomForestRegressor
        │
   Leave-One-Bearing-Out 评估 → MAE / RMSE / R²
```

**为什么用 LOSO 而不是随机划分**：同一轴承相邻帧的振动高度相关，随机 K 折会把「同一条退化曲线上的邻近点」同时放进训练集和测试集，得到虚高的精度。按轴承整体留出才能反映「新轴承上线」的真实场景。

## 数据集

⚠️ **本项目使用可复现的仿真振动数据，不是产线实测数据。**

| 项 | 值 |
| --- | --- |
| 轴承数 / 每轴承帧数 | 8 / 200 |
| 采样率 / 每帧点数 | 12 kHz / 2048 |
| 轴转频 fr | 30 Hz |
| 外圈故障特征频率 BPFO | 3.58 × fr ≈ 107.4 Hz |
| 结构共振频率 | 3000 Hz |
| 额定寿命 | 100 h |
| 随机种子 | 20261130 |

退化过程：健康期为高斯本底噪声加转频谐波；退化起始点之后出现周期性冲击（局部剥落滚过外圈），冲击幅值按幂函数增长并激发结构共振。每个轴承有各自随机但可复现的退化起始点（0.45–0.59）。峭度从约 3.1 上升到约 4.9，RMS 从 0.050 上升到 0.120，符合轴承退化的典型趋势。

数据文件（`data/vibration.npz`，约 11 MB）不入库，运行脚本自动生成。

## 特征清单

| 类别 | 特征 |
| --- | --- |
| 时域（9） | `rms` `std` `peak` `crest_factor` `kurtosis` `skewness` `shape_factor` `clearance_factor` `impulse_factor` |
| 频域（5） | `spectral_centroid` `spectral_std` `band_low` `band_mid` `band_high` |
| 包络域（3） | `env_bpfo_1x` `env_bpfo_2x` `env_bpfo_3x` |

峭度与峰值因子对早期冲击敏感；包络谱（共振解调）把高频共振中的故障重复频率提取出来，是滚动轴承诊断的经典手段。

## 快速开始

```bash
git clone https://github.com/kai7850/bearing-rul-prediction.git
cd bearing-rul-prediction
pip install -r requirements.txt

python generate_data.py --preview   # 生成并预览仿真数据
python train_eval.py                # 训练、LOSO 评估、出图
```

输出：

```
results/
├── metrics.json               # 三模型指标、每折结果、特征重要性
├── fig_degradation.png        # 退化特征演化
├── fig_predictions.png        # 预测散点 + 单轴承 RUL 跟踪
└── fig_feature_importance.png # 特征重要性 Top-10
```

也可单独调用特征提取：

```python
from features import extract_features, FEATURE_NAMES
import numpy as np
x = np.random.default_rng(0).normal(0, 0.05, 2048)
f = extract_features(x)
print(dict(zip(FEATURE_NAMES, np.round(f, 4))))
```

## 项目结构

```
bearing-rul-prediction/
├── generate_data.py    # 可复现的全寿命振动仿真
├── features.py         # 17 维时/频/包络域特征提取 + 缓存
├── train_eval.py       # LOSO 评估、三模型对比、可视化
├── requirements.txt
├── LICENSE
├── README.md
├── data/               # 运行时生成（不入库）
└── results/            # 指标与图表
```

## 局限与后续

- 仿真数据用于验证**方法链路**，不能直接说明现场精度；迁移到真实数据需要重新标定退化模型与寿命标注。
- RUL 标签按线性衰减构造，真实轴承的退化往往是非线性且存在突变。
- 未使用深度学习模型；这里刻意选择树模型 + 手工特征，保证小样本下可解释、可部署、可在边缘设备上跑。
- 健康基线归一化需要每个轴承上线初期的一段健康数据，冷启动场景需另做处理。
- 后续可扩展：退化起始点无监督检测、单调性约束的 RUL 平滑、公开实测数据集（如 NASA IMS / XJTU-SY）上的迁移验证。

## License

MIT
