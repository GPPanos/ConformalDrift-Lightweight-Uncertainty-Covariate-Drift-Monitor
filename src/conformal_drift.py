import numpy as np
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

class ConformalDriftMonitor:
    def __init__(self, alpha: float = 0.10):
        """
        alpha: معدل الخطأ المسموح به (0.10 تعني ضمان تغطية نظري 90%).
        """
        self.alpha = alpha
        self.model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=42)
        )
        self.q_hat = None
        self.reference_X = None

    def fit(self, X_train, y_train, X_cal, y_cal):
        self.reference_X = X_train.copy()
        self.model.fit(X_train, y_train)

        # حساب درجات عدم التوافق على بيانات المعايرة
        cal_probs = self.model.predict_proba(X_cal)
        n = len(y_cal)
        nonconformity_scores = 1.0 - cal_probs[np.arange(n), y_cal.to_numpy()]

        # حساب الشريحة الكمية المصححة للعينة المحدودة
        q_level = np.ceil((n + 1) * (1 - self.alpha)) / n
        q_level = min(max(q_level, 0.0), 1.0)
        self.q_hat = float(np.quantile(nonconformity_scores, q_level, method="higher"))
        return self

    def predict_sets(self, X):
        probs = self.model.predict_proba(X)
        threshold = 1.0 - self.q_hat
        prediction_sets = []
        for p in probs:
            pred_set = [cls for cls, prob in enumerate(p) if prob >= threshold]
            prediction_sets.append(pred_set)
        return prediction_sets, probs

    def evaluate_conformal(self, X, y_true):
        pred_sets, probs = self.predict_sets(X)
        y_arr = y_true.to_numpy()

        coverage = np.mean([y_arr[i] in pred_sets[i] for i in range(len(y_arr))])
        avg_set_size = np.mean([len(s) for s in pred_sets])
        ambiguous_rate = np.mean([len(s) > 1 for s in pred_sets])
        empty_rate = np.mean([len(s) == 0 for s in pred_sets])
        base_accuracy = np.mean(np.argmax(probs, axis=1) == y_arr)

        return {
            "base_accuracy": round(float(base_accuracy), 4),
            "empirical_coverage": round(float(coverage), 4),
            "target_coverage": round(1.0 - self.alpha, 4),
            "avg_set_size": round(float(avg_set_size), 4),
            "ambiguous_rate": round(float(ambiguous_rate), 4),
            "empty_set_rate": round(float(empty_rate), 4),
        }

    def detect_feature_drift(self, X_new, p_threshold: float = 0.01):
        drifted_features = []
        for col in self.reference_X.columns:
            stat, p_val = ks_2samp(self.reference_X[col], X_new[col])
            if p_val < p_threshold:
                drifted_features.append({
                    "feature": col,
                    "ks_stat": round(float(stat), 4),
                    "p_value": round(float(p_val), 6)
                })
        drifted_features.sort(key=lambda x: x["ks_stat"], reverse=True)
        return {
            "drift_detected": len(drifted_features) > 0,
            "num_drifted_features": len(drifted_features),
            "top_drifted_features": drifted_features[:5]
        }
