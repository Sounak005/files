"""
End-to-end anomaly detection pipeline.

Run:  python main.py

Produces:
    outputs/transactions.csv        - the synthetic dataset
    outputs/results_summary.csv     - precision/recall/F1 per method
    outputs/comparison_plot.png     - visual comparison of all 4 methods
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

from data_generator import generate_transactions
from detectors import ZScoreDetector, IQRDetector, IsolationForestDetector, LOFDetector

FEATURE_COLS = ["amount", "hour_of_day", "txn_velocity_1h", "merchant_risk_score"]


def evaluate(y_true, y_pred, name):
    p = precision_score(y_true, y_pred, zero_division=0)
    r = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    print(f"{name:22s}  precision={p:.2f}  recall={r:.2f}  f1={f1:.2f}  "
          f"(TP={tp} FP={fp} FN={fn} TN={tn})")
    return {"method": name, "precision": p, "recall": r, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main():
    print("=" * 70)
    print("ANOMALY DETECTION PIPELINE — synthetic transaction data")
    print("=" * 70)

    # 1. Generate data
    df = generate_transactions(n_normal=2000, n_anomalies=60, seed=42)
    df.to_csv("outputs/transactions.csv", index=False)
    X = df[FEATURE_COLS].values
    y_true = df["is_anomaly"].values
    print(f"\nDataset: {len(df)} transactions, {y_true.sum()} true anomalies "
          f"({y_true.mean()*100:.1f}%)\n")

    # 2. Run detectors
    detectors = {
        "Z-Score":           ZScoreDetector(threshold=3.0),
        "IQR":               IQRDetector(k=1.5),
        "Isolation Forest":  IsolationForestDetector(contamination=0.03),
        "Local Outlier Factor": LOFDetector(contamination=0.03),
    }

    predictions = {}
    results = []
    print("-" * 70)
    for name, det in detectors.items():
        y_pred = det.fit_predict(X)
        predictions[name] = y_pred
        results.append(evaluate(y_true, y_pred, name))
    print("-" * 70)

    results_df = pd.DataFrame(results)
    results_df.to_csv("outputs/results_summary.csv", index=False)

    # 3. Visualize
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # Ground truth scatter
    ax = axes[0, 0]
    ax.scatter(df["amount"], df["hour_of_day"], c=y_true, cmap="coolwarm", s=15, alpha=0.7)
    ax.set_title("Ground Truth")
    ax.set_xlabel("amount ($)")
    ax.set_ylabel("hour of day")
    ax.set_xscale("log")

    # Each detector's predictions
    positions = [(0, 1), (0, 2), (1, 0), (1, 1)]
    for (r, c), (name, y_pred) in zip(positions, predictions.items()):
        ax = axes[r, c]
        ax.scatter(df["amount"], df["hour_of_day"], c=y_pred, cmap="coolwarm", s=15, alpha=0.7)
        ax.set_title(name)
        ax.set_xlabel("amount ($)")
        ax.set_ylabel("hour of day")
        ax.set_xscale("log")

    # F1 comparison bar chart
    ax = axes[1, 2]
    ax.bar(results_df["method"], results_df["f1"], color="#4C72B0")
    ax.set_title("F1 Score by Method")
    ax.set_ylabel("F1 score")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=30)

    plt.tight_layout()
    plt.savefig("outputs/comparison_plot.png", dpi=140)
    print("\nSaved: outputs/transactions.csv, outputs/results_summary.csv, "
          "outputs/comparison_plot.png")


if __name__ == "__main__":
    main()
