import os
import json
import pandas as pd
import matplotlib.pyplot as plt
from conformal_drift import ConformalDriftMonitor

def main():
    os.makedirs("results", exist_ok=True)

    train_df = pd.read_csv("data/processed/train.csv")
    cal_df = pd.read_csv("data/processed/calibration.csv")
    clean_df = pd.read_csv("data/processed/test_clean.csv")
    drifted_df = pd.read_csv("data/processed/test_drifted.csv")

    X_train, y_train = train_df.drop(columns=["target"]), train_df["target"]
    X_cal, y_cal = cal_df.drop(columns=["target"]), cal_df["target"]
    X_clean, y_clean = clean_df.drop(columns=["target"]), clean_df["target"]
    X_drift, y_drift = drifted_df.drop(columns=["target"]), drifted_df["target"]

    monitor = ConformalDriftMonitor(alpha=0.10)
    monitor.fit(X_train, y_train, X_cal, y_cal)

    clean_eval = monitor.evaluate_conformal(X_clean, y_clean)
    clean_drift = monitor.detect_feature_drift(X_clean)

    drift_eval = monitor.evaluate_conformal(X_drift, y_drift)
    drift_report = monitor.detect_feature_drift(X_drift)

    summary = {
        "q_hat_threshold": round(monitor.q_hat, 4),
        "clean_distribution": {
            "conformal_metrics": clean_eval,
            "drift_check": clean_drift
        },
        "drifted_distribution": {
            "conformal_metrics": drift_eval,
            "drift_check": drift_report
        }
    }

    with open("results/metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # رسم مقارنة بصرية واضحة
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    labels = ["Clean Data", "Drifted Data"]
    coverages = [clean_eval["empirical_coverage"], drift_eval["empirical_coverage"]]
    accuracies = [clean_eval["base_accuracy"], drift_eval["base_accuracy"]]
    set_sizes = [clean_eval["avg_set_size"], drift_eval["avg_set_size"]]

    x = [0, 1]
    width = 0.32
    axes[0].bar([i - width/2 for i in x], accuracies, width=width, label="Base Accuracy", color="#4C78A8")
    axes[0].bar([i + width/2 for i in x], coverages, width=width, label="Conformal Coverage", color="#54A24B")
    axes[0].axhline(0.90, color="#E45756", linestyle="--", linewidth=1.2, label="Target Coverage (90%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0, 1.1)
    axes[0].set_title("Accuracy vs. Empirical Coverage")
    axes[0].legend()

    axes[1].bar(labels, set_sizes, color=["#72B7B2", "#F58518"], width=0.45)
    axes[1].set_title("Average Prediction Set Size (Uncertainty)")
    axes[1].set_ylabel("Mean Set Size")
    axes[1].set_ylim(0, 2.2)

    plt.tight_layout()
    plt.savefig("results/conformal_drift.png", dpi=150)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
