# -*- coding: utf-8 -*-
"""
generate_data.py — 生成可复现的轴承全寿命振动仿真数据。

物理假设（仿真数据，非产线实测）
--------------------------------
* 采样率 12 kHz，每帧 2048 点（约 0.171 s），每个轴承采集 200 帧
* 轴转频 30 Hz，外圈故障特征频率 BPFO ≈ 3.58 × fr ≈ 107.4 Hz
* 健康期：本底高斯噪声 + 转频及其二次谐波的微弱周期成分
* 退化期：出现周期性冲击（局部剥落滚动过外圈），冲击幅值随退化程度
          按幂函数增长，并激发约 3 kHz 的结构共振
* 每个轴承有各自随机（但可复现）的退化起始点与失效速率
* 标签 RUL = 剩余帧数 / 总帧数 × 额定寿命 100 h

所有随机性由固定种子控制，任何人 clone 后都能生成逐位相同的数据集。

用法
----
    python generate_data.py                 # 生成并缓存到 data/vibration.npz
    python generate_data.py --preview       # 附带打印前几帧的统计量
"""

from __future__ import annotations

import argparse
import os
from typing import Dict

import numpy as np

FS = 12000.0            # 采样率 Hz
N_SAMPLES = 2048        # 每帧采样点数
FR = 30.0               # 轴转频 Hz
BPFO = 3.58 * FR        # 外圈故障特征频率 Hz
F_RESONANCE = 3000.0    # 结构共振频率 Hz
IMPACT_DECAY = 600.0    # 冲击响应衰减系数 1/s（≈1.7 ms 时间常数，保证冲击稀疏）

N_BEARINGS = 8
N_FRAMES = 200
RATED_LIFE_HOURS = 100.0
BASE_SEED = 20261130

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DATA_PATH = os.path.join(DATA_DIR, "vibration.npz")


def _simulate_frame(
    rng: np.random.Generator,
    frame_idx: int,
    n_frames: int,
    onset: float,
    amp_scale: float,
    noise_base: float,
) -> np.ndarray:
    """生成单帧振动信号。"""
    start_t = frame_idx * N_SAMPLES / FS
    t = start_t + np.arange(N_SAMPLES) / FS

    progress = frame_idx / (n_frames - 1)
    # 退化度：退化起始点之前为 0，之后按幂函数增长到 1
    degradation = np.clip((progress - onset) / (1.0 - onset), 0.0, 1.0) ** 2.2

    # 本底噪声 + 转频成分
    signal = rng.normal(0.0, noise_base + 0.055 * degradation, N_SAMPLES)
    signal += 0.020 * np.sin(2 * np.pi * FR * t)
    signal += 0.010 * np.sin(2 * np.pi * 2 * FR * t + 0.7)

    # 周期性冲击响应：τ = t mod (1/BPFO)，等效于等间隔冲击串的衰减振荡
    # 用取模代替逐个冲击叠加，既物理等价又便于向量化
    impact_period = 1.0 / BPFO
    tau = np.mod(t + 0.003, impact_period)
    amplitude = (0.004 + amp_scale * degradation) * (0.9 + 0.2 * rng.random())
    impulse_response = amplitude * np.exp(-IMPACT_DECAY * tau) * np.sin(
        2 * np.pi * F_RESONANCE * tau
    )
    signal += impulse_response

    return signal.astype(np.float32)


def generate_dataset(
    n_bearings: int = N_BEARINGS,
    n_frames: int = N_FRAMES,
    seed: int = BASE_SEED,
) -> Dict[str, np.ndarray]:
    """生成完整数据集。

    返回
    ----
    signals : float32, shape (n_bearings, n_frames, N_SAMPLES)
    rul     : float32, shape (n_bearings, n_frames)，单位小时
    bearings: int32,   shape (n_bearings, n_frames)，轴承编号（用于分组交叉验证）
    onsets  : float32, shape (n_bearings,)，各轴承退化起始点（0–1）
    """
    rng = np.random.default_rng(seed)
    signals = np.empty((n_bearings, n_frames, N_SAMPLES), dtype=np.float32)
    onsets = np.empty(n_bearings, dtype=np.float32)

    for b in range(n_bearings):
        onset = float(rng.uniform(0.35, 0.62))
        amp_scale = float(rng.uniform(0.55, 0.95))
        noise_base = float(rng.uniform(0.035, 0.060))
        onsets[b] = onset
        for f in range(n_frames):
            signals[b, f] = _simulate_frame(
                rng, f, n_frames, onset, amp_scale, noise_base
            )

    # 剩余寿命：从额定寿命线性衰减到 0
    rul = (1.0 - np.arange(n_frames) / (n_frames - 1)) * RATED_LIFE_HOURS
    rul = np.tile(rul, (n_bearings, 1)).astype(np.float32)
    bearings = np.repeat(
        np.arange(n_bearings, dtype=np.int32)[:, None], n_frames, axis=1
    )

    return {
        "signals": signals,
        "rul": rul,
        "bearings": bearings,
        "onsets": onsets,
    }


def save_dataset(path: str = DATA_PATH, **kwargs) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = generate_dataset(**kwargs)
    np.savez_compressed(path, **data)
    return path


def load_dataset(path: str = DATA_PATH) -> Dict[str, np.ndarray]:
    if not os.path.exists(path):
        save_dataset(path)
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def main() -> None:
    parser = argparse.ArgumentParser(description="生成轴承全寿命振动仿真数据集")
    parser.add_argument("--preview", action="store_true", help="打印前几帧统计量")
    args = parser.parse_args()

    path = save_dataset()
    data = load_dataset(path)
    print(f"数据集已生成: {path}")
    print(f"  信号形状 : {data['signals'].shape}  (轴承数, 帧数, 每帧采样点)")
    print(f"  RUL 形状 : {data['rul'].shape}")
    print(f"  文件大小 : {os.path.getsize(path) / 1024 / 1024:.2f} MB")
    print(f"  退化起始 : {np.round(data['onsets'], 3).tolist()}")
    if args.preview:
        sig = data["signals"]
        print("\n轴承 0 的 RMS 演化（每 20 帧取一帧）:")
        for f in range(0, N_FRAMES, 20):
            x = sig[0, f]
            print(f"  帧 {f:>3}  RUL={data['rul'][0, f]:6.1f} h  "
                  f"RMS={np.sqrt(np.mean(x ** 2)):.4f}  "
                  f"峭度={np.mean((x - x.mean()) ** 4) / x.std() ** 4:.2f}")


if __name__ == "__main__":
    main()
