# 轴承剩余寿命预测

`bearing-rul-prediction` · 振动特征提取 + 随机森林 · Python 3.9+ · MIT 许可

从原始振动信号提取时域、频域、包络域共 17 个特征，回归轴承剩余寿命（RUL），
并对比「逐轴承健康基线归一化」对跨轴承泛化能力的提升。
全流程可复现：数据由固定种子仿真生成，一条命令即可从零跑出指标和图表。

---

## 结果

严格按轴承整体留出（Leave-One-Bearing-Out，每次留出 1 个轴承的全部 200 帧），8 折平均：

| 模型 | MAE (h) | RMSE (h) | R² |
| --- | ---: | ---: | ---: |
| Ridge 回归（基线） | 13.814 | 17.144 | 0.6508 |
| 随机森林 | 12.216 | 16.413 | 0.6800 |
| 随机森林 + 健康基线归一化 | **11.236** | **15.054** | **0.7308** |

跨轴承场景下，个体本底振动差异是主要误差来源。用每个轴承自身早期无标签数据做标准化，
把 R² 从 0.68 提到 0.73，且不引入标签泄漏。

![退化特征演化](results/fig_degradation.png)

![按轴承留出的预测结果](results/fig_predictions.png)

![特征重要性](results/fig_feature_importance.png)

幅值类特征主导（`rms` 0.382、`std` 0.347），包络谱故障频率特征
（`env_bpfo_1x` 0.052、`env_bpfo_2x` 0.021）提供补充信息。

## 方法

```
原始振动信号 (12 kHz × 2048 点/帧)
   ├─ 时域：RMS / 峭度 / 峰值因子 / 波形·裕度·脉冲因子 …
   ├─ 频域：谱质心 / 谱散度 / 三段频带能量占比
   └─ 包络域：Hilbert 解调 → BPFO 及 2×、3× 倍频能量占比
        ↓
   17 维特征向量 / 帧
        ↓
   [可选] 逐轴承健康基线归一化（前 20 帧均值 / 标准差）
        ↓
   Ridge / 随机森林
        ↓
   按轴承整体留出评估 → MAE / RMSE / R²
```

**为什么不用随机 K 折**：同一轴承相邻帧的振动高度相关，随机划分会把同一条退化曲线上的
邻近点同时放进训练集和测试集，得到虚高的精度。按轴承整体留出，才接近「新轴承上线」的真实场景。

## 数据说明

**本项目使用可复现的仿真振动数据，不是产线实测数据。**

| 项 | 值 |
| --- | --- |
| 轴承数 / 每轴承帧数 | 8 / 200 |
| 采样率 / 每帧点数 | 12 kHz / 2048 |
| 轴转频 / 外圈故障特征频率 | 30 Hz / BPFO ≈ 107.4 Hz |
| 结构共振频率 / 额定寿命 | 3000 Hz / 100 h |
| 随机种子 | 20261130 |

健康期为高斯本底噪声加转频谐波；退化起始后叠加周期性冲击（局部剥落滚过外圈），
冲击幅值按幂函数增长并激发结构共振，每个轴承的退化起始点随机但可复现。
峭度从约 3.1 升到 4.9，RMS 从 0.050 升到 0.120，符合轴承退化的典型趋势。
`data/vibration.npz`（约 11 MB）不入库，运行脚本自动生成。

## 特征清单

| 类别 | 特征 |
| --- | --- |
| 时域（9） | rms、std、peak、crest_factor、kurtosis、skewness、shape_factor、clearance_factor、impulse_factor |
| 频域（5） | spectral_centroid、spectral_std、band_low、band_mid、band_high |
| 包络域（3） | env_bpfo_1x、env_bpfo_2x、env_bpfo_3x |

峭度和峰值因子对早期冲击敏感；包络谱（共振解调）把高频共振中的故障重复频率提取出来，
是滚动轴承诊断的经典手段。

## 跑起来

```bash
git clone https://github.com/kai7850/bearing-rul-prediction.git
cd bearing-rul-prediction
pip install -r requirements.txt

python generate_data.py --preview   # 生成并预览仿真数据
python train_eval.py                # 训练、评估、出图
```

输出到 `results/`：`metrics.json`（三模型指标、每折结果、特征重要性）与三张图。

单独调用特征提取：

```python
from features import extract_features, FEATURE_NAMES
import numpy as np

x = np.random.default_rng(0).normal(0, 0.05, 2048)
f = extract_features(x)
print(dict(zip(FEATURE_NAMES, np.round(f, 4))))
```

## 目录

```
bearing-rul-prediction/
├── generate_data.py    # 可复现的全寿命振动仿真
├── features.py         # 17 维特征提取 + 缓存
├── train_eval.py       # 按轴承留出评估、三模型对比、可视化
├── requirements.txt
├── LICENSE
├── README.md
├── data/               # 运行时生成（不入库）
└── results/            # 指标与图表
```

## 局限与后续

- 仿真数据用于验证方法链路，不能直接说明现场精度；迁移到真实数据需重新标定退化模型与寿命标注。
- RUL 标签按线性衰减构造，真实轴承的退化往往非线性且存在突变。
- 刻意选用树模型 + 手工特征，保证小样本下可解释、可部署、能在边缘设备上跑，未使用深度学习。
- 健康基线归一化需要轴承上线初期的一段健康数据，冷启动场景要另做处理。
- 后续可做：退化起始点无监督检测、单调性约束的 RUL 平滑、在公开实测数据集上的迁移验证。

## 许可

MIT
