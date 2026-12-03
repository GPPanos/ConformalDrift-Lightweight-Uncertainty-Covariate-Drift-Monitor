import os
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

def main():
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    dataset = load_breast_cancer(as_frame=True)
    df = dataset.frame
    df.to_csv("data/raw/breast_cancer.csv", index=False)

    X = df.drop(columns=["target"])
    y = df["target"]

    # تقسيم: 50% تدريب، 25% معايرة، 25% اختبار
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.50, random_state=42, stratify=y
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    train_df = X_train.copy()
    train_df["target"] = y_train

    cal_df = X_cal.copy()
    cal_df["target"] = y_cal

    clean_test_df = X_test.copy()
    clean_test_df["target"] = y_test

    # محاكاة انحراف توزيعي على أهم 5 ميزات (إزاحة + تضخيم تباين)
    rng = np.random.default_rng(42)
    drifted_X = X_test.copy()
    top_features = drifted_X.columns[:5]
    for col in top_features:
        std = drifted_X[col].std()
        drifted_X[col] = drifted_X[col] + 1.8 * std + rng.normal(0, 0.5 * std, size=len(drifted_X))

    drifted_test_df = drifted_X.copy()
    drifted_test_df["target"] = y_test

    train_df.to_csv("data/processed/train.csv", index=False)
    cal_df.to_csv("data/processed/calibration.csv", index=False)
    clean_test_df.to_csv("data/processed/test_clean.csv", index=False)
    drifted_test_df.to_csv("data/processed/test_drifted.csv", index=False)
    print("Data preparation completed successfully.")

if __name__ == "__main__":
    main()
