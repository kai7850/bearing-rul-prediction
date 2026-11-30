# -*- coding: utf-8 -*-
"""
train_eval.py — 轴承剩余寿命 (RUL) 预测：训练、交叉验证、评估与可视化。

评估协议：Leave-One-Bearing-Out (LOSO)
    每次留出 1 个轴承的全部 200 帧作为测试集，其余 7 个轴承训练。
    同一轴承的帧绝不会同时出现在训练集和测试集，避免时间相邻样本
    高度相关造成的「伪高精度」。

    另外对比「逐轴承健康基线归一化」：用每个轴承自身早期 20 帧的
    无标签数据做标准化，抑制个体本底差异（无需标签，不构成泄漏）。

用法
----
    python train_eval.py
"""

from __future__ import annotations

import json
import os
from typing import Callable, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURE_NAMES, RESULTS_DIR, build_or_load_features
from generate_data import N_FRAMES, RATED_LIFE_HOURS

RANDOM_STATE = 42

MODELS: Dict[str, Callable] = {
    "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
    "random_forest": lambda: RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=3,
        max_features=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "random_forest_normalized": lambda: RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=3,
        max_features=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
}

MODEL_LABELS = {
    "ridge": "Ridge (baseline)",
    "random_forest": "Random Forest",
    "random_forest_normalized": "RF + health-baseline norm",
}

BEST_MODEL = "random_forest_normalized"
BASELINE_FRAMES = 20


def normalize_by_health_baseline(F: np.ndarray,
                                 baseline_frames: int = BASELINE_FRAMES) -> np.ndarray:
    """逐轴承用健康期前 N 帧的均值 / 标准差做标准化，抑制个体本底差异。

    仅使用该轴承自身早期无标签数据，不需要 RUL 标签，因此在 LOSO 评估下
    不构成标签泄漏；在线部署时同样可以先采集一段健康基线再归一化。
    """
    base = F[:, :baseline_frames, :]
    mean = base.mean(axis=1, keepdims=True)
    std = base.std(axis=1, keepdims=True) + 1e-8
    return (F - mean) / std


def loso_predict(model_factory: Callable, X: np.ndarray, y: np.ndarray,
                 groups: np.ndarray) -> np.ndarray:
    """按轴承分组的留一交叉验证，返回与 y 等长的预测值。"""
    pred = np.empty_like(y, dtype=np.float64)
    for b in np.unique(groups):
        train, test = groups != b, groups == b
        model = model_factory()
        model.fit(X[train], y[train])
        pred[test] = model.predict(X[test])
    return pred


def score(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def per_bearing_scores(y: np.ndarray, pred: np.ndarray,
                       groups: np.ndarray) -> list:
    out = []
    for b in np.unique(groups):
        m = groups == b
        out.append({"bearing": int(b), **score(y[m], pred[m])})
    return out


def plot_degradation(F: np.ndarray, path: str) -> None:
    """退化特征随运行时间的变化（以轴承 0、1 为例）。"""
    picks = ["rms", "kurtosis", "env_bpfo_1x"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    frames = np.arange(N_FRAMES)
    for ax, name in zip(axes, picks):
        j = FEATURE_NAMES.index(name)
        for b, style in ((0, "-"), (1, "--")):
            ax.plot(frames, F[b, :, j], style, lw=1.4, label=f"Bearing {b + 1}")
        ax.set_title(name)
        ax.set_xlabel("Frame index (time →)")
        ax.set_ylabel("Feature value")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Vibration features during bearing degradation", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_predictions(y: np.ndarray, pred: np.ndarray, groups: np.ndarray,
                     path: str) -> None:
    """LOSO 预测结果：全体散点 + 单轴承 RUL 跟踪曲线。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))

    ax1.scatter(y, pred, s=6, alpha=0.35, edgecolors="none")
    lim = [0, RATED_LIFE_HOURS]
    ax1.plot(lim, lim, "r--", lw=1.2, label="Ideal")
    ax1.set_xlabel("True RUL (h)")
    ax1.set_ylabel("Predicted RUL (h)")
    ax1.set_title("LOSO predictions (RF + health-baseline norm)")
    ax1.set_xlim(lim); ax1.set_ylim(lim)
    ax1.grid(alpha=0.3); ax1.legend(fontsize=9)

    for b, color in ((0, "#1f77b4"), (3, "#d62728"), (6, "#2ca02c")):
        m = groups == b
        idx = np.where(m)[0]
        ax2.plot(idx, y[m], color=color, lw=1.6, label=f"B{b + 1} true")
        ax2.plot(idx, pred[m], color=color, lw=1.4, ls="--", alpha=0.85,
                 label=f"B{b + 1} pred")
    ax2.set_xlabel("Sample index")
    ax2.set_ylabel("RUL (h)")
    ax2.set_title("RUL tracking on held-out bearings")
    ax2.grid(alpha=0.3); ax2.legend(fontsize=8, ncol=2)

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_importance(importances: np.ndarray, path: str) -> None:
    order = np.argsort(importances)[-10:][::-1]
    names = [FEATURE_NAMES[i] for i in order]
    vals = importances[order]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.barh(range(len(names)), vals, color="#4c72b0")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Gini importance")
    ax.set_title("Top-10 features (Random Forest)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    d = build_or_load_features()
    F, y_2d, g_2d = d["features"], d["rul"], d["bearings"]
    n_bearings, n_frames, n_features = F.shape

    X = F.reshape(-1, n_features)
    X_norm = normalize_by_health_baseline(F).reshape(-1, n_features)
    y = y_2d.reshape(-1).astype(np.float64)
    groups = g_2d.reshape(-1)

    DATASETS = {
        "ridge": X,
        "random_forest": X,
        "random_forest_normalized": X_norm,
    }

    results: Dict = {
        "protocol": "Leave-One-Bearing-Out (8 folds)",
        "dataset": {
            "n_bearings": int(n_bearings),
            "frames_per_bearing": int(n_frames),
            "n_samples": int(X.shape[0]),
            "n_features": int(n_features),
            "rated_life_hours": RATED_LIFE_HOURS,
            "note": "Reproducible simulated vibration, not field measurement",
        },
        "models": {},
        "per_bearing": {},
        "feature_importance_top10": [],
    }

    predictions = {}
    for key, factory in MODELS.items():
        pred = loso_predict(factory, DATASETS[key], y, groups)
        predictions[key] = pred
        s = score(y, pred)
        results["models"][key] = {"label": MODEL_LABELS[key], **s}
        results["per_bearing"][key] = per_bearing_scores(y, pred, groups)
        print(f"{MODEL_LABELS[key]:<22} MAE={s['mae']:6.3f} h  "
              f"RMSE={s['rmse']:6.3f} h  R2={s['r2']:.4f}")

    # 特征重要性（在全量数据上重新拟合一次，仅用于解释，不参与评估）
    final_rf = MODELS[BEST_MODEL]()
    final_rf.fit(X_norm, y)
    imp = final_rf.feature_importances_
    order = np.argsort(imp)[::-1][:10]
    results["feature_importance_top10"] = [
        {"feature": FEATURE_NAMES[i], "importance": round(float(imp[i]), 4)}
        for i in order
    ]

    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    plot_degradation(F, os.path.join(RESULTS_DIR, "fig_degradation.png"))
    plot_predictions(y, predictions[BEST_MODEL], groups,
                     os.path.join(RESULTS_DIR, "fig_predictions.png"))
    plot_importance(imp, os.path.join(RESULTS_DIR, "fig_feature_importance.png"))

    print(f"\n结果与图表已写入 {RESULTS_DIR}/")
    print("Top-5 特征: " + ", ".join(
        f"{r['feature']} ({r['importance']})" for r in results["feature_importance_top10"][:5]
    ))


if __name__ == "__main__":
    main()
