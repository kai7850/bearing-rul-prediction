# -*- coding: utf-8 -*-
"""
features.py — 振动信号的时域 / 频域 / 包络域特征提取。

轴承退化在振动信号上的典型表现：
* 时域：RMS 缓慢上升，冲击出现后峭度、峰值因子显著增大
* 频域：能量从低频向结构共振带迁移，谱质心偏移
* 包络域：故障特征频率 BPFO 及其倍频处的能量占比上升（共振解调）

提取 17 个特征，全部为单帧信号可直接计算的标量，便于在线部署。
"""

from __future__ import annotations

import os
from typing import Dict, List

import numpy as np
from scipy.signal import hilbert

from generate_data import FS, BPFO, DATA_PATH, load_dataset

EPS = 1e-12

FEATURE_NAMES: List[str] = [
    "rms",                  # 有效值
    "std",                  # 标准差
    "peak",                 # 峰值
    "crest_factor",         # 峰值因子
    "kurtosis",             # 峭度（对冲击敏感）
    "skewness",             # 偏度
    "shape_factor",         # 波形因子
    "clearance_factor",     # 裕度因子
    "impulse_factor",       # 脉冲因子
    "spectral_centroid",    # 谱质心
    "spectral_std",         # 谱散度
    "band_low",             # 0–500 Hz 能量占比
    "band_mid",             # 500–2000 Hz 能量占比
    "band_high",            # 2000–6000 Hz 能量占比
    "env_bpfo_1x",          # 包络谱 BPFO 基频能量占比
    "env_bpfo_2x",          # 包络谱 2×BPFO 能量占比
    "env_bpfo_3x",          # 包络谱 3×BPFO 能量占比
]

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FEATURE_PATH = os.path.join(RESULTS_DIR, "features.npz")


def _band_mask(freqs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (freqs >= lo) & (freqs < hi)


def extract_features(signal: np.ndarray, fs: float = FS, bpfo: float = BPFO) -> np.ndarray:
    """从单帧振动信号提取 17 维特征向量。"""
    x = np.asarray(signal, dtype=np.float64)
    x = x - x.mean()
    n = x.size

    abs_x = np.abs(x)
    rms = float(np.sqrt(np.mean(x ** 2)))
    std = float(x.std())
    peak = float(abs_x.max())
    abs_mean = float(abs_x.mean())
    sqrt_abs_mean = float(np.sqrt(abs_x).mean())

    # --- 时域 ---
    kurtosis = float(np.mean(x ** 4) / (std ** 4 + EPS))
    skewness = float(np.mean(x ** 3) / (std ** 3 + EPS))
    crest_factor = peak / (rms + EPS)
    shape_factor = rms / (abs_mean + EPS)
    clearance_factor = peak / (sqrt_abs_mean ** 2 + EPS)
    impulse_factor = peak / (abs_mean + EPS)

    # --- 频域（加 Hann 窗抑制泄漏）---
    window = np.hanning(n)
    spec = np.abs(np.fft.rfft(x * window))
    power = spec ** 2 + EPS
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    total_power = power.sum()
    spectral_centroid = float((freqs * power).sum() / total_power)
    spectral_std = float(
        np.sqrt(((freqs - spectral_centroid) ** 2 * power).sum() / total_power)
    )
    band_low = float(power[_band_mask(freqs, 0, 500)].sum() / total_power)
    band_mid = float(power[_band_mask(freqs, 500, 2000)].sum() / total_power)
    band_high = float(power[_band_mask(freqs, 2000, 6000)].sum() / total_power)

    # --- 包络域（Hilbert 解调）---
    envelope = np.abs(hilbert(x))
    envelope = envelope - envelope.mean()
    env_power = np.abs(np.fft.rfft(envelope * window)) ** 2
    env_total = env_power.sum() + EPS
    bpfo_ratios = []
    for k in (1, 2, 3):
        f0 = k * bpfo
        mask = _band_mask(freqs, f0 - 4.0, f0 + 4.0)
        bpfo_ratios.append(float(env_power[mask].sum() / env_total))

    return np.array(
        [
            rms, std, peak, crest_factor, kurtosis, skewness,
            shape_factor, clearance_factor, impulse_factor,
            spectral_centroid, spectral_std, band_low, band_mid, band_high,
            *bpfo_ratios,
        ],
        dtype=np.float64,
    )


def extract_dataset(signals: np.ndarray) -> np.ndarray:
    """批量提取，返回 shape (n_bearings, n_frames, n_features)。"""
    n_bearings, n_frames, _ = signals.shape
    feats = np.empty((n_bearings, n_frames, len(FEATURE_NAMES)), dtype=np.float32)
    for b in range(n_bearings):
        for f in range(n_frames):
            feats[b, f] = extract_features(signals[b, f])
    return feats


def build_or_load_features(path: str = FEATURE_PATH) -> Dict[str, np.ndarray]:
    """提取并缓存特征；缓存存在则直接读取。"""
    if os.path.exists(path):
        with np.load(path) as f:
            return {k: f[k] for k in f.files}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = load_dataset(DATA_PATH)
    feats = extract_dataset(data["signals"])
    np.savez_compressed(
        path,
        features=feats,
        rul=data["rul"],
        bearings=data["bearings"],
        onsets=data["onsets"],
    )
    return {"features": feats, "rul": data["rul"],
            "bearings": data["bearings"], "onsets": data["onsets"]}


if __name__ == "__main__":
    d = build_or_load_features()
    print(f"特征矩阵: {d['features'].shape} (轴承数, 帧数, 特征数)")
    print(f"缓存位置: {FEATURE_PATH}")
    print("\n特征清单:")
    for i, name in enumerate(FEATURE_NAMES, 1):
        print(f"  {i:>2}. {name}")
    print("\n轴承 0 首帧 / 末帧对比:")
    for i in (0, 5, 9, 12, 14):
        print(f"  {FEATURE_NAMES[i]:<18} "
              f"{d['features'][0, 0, i]:10.4f}  ->  {d['features'][0, -1, i]:10.4f}")
