 ConformalDrift-Lightweight-Uncertainty-Covariate-Drift-Monitor
 Lightweight Conformal Prediction & Covariate Drift Monitor

A reproducible, zero-heavy-dependency implementation of **Split Conformal Prediction** combined with **Kolmogorov-Smirnov Covariate Drift Detection** built for Renku.

 Overview
Standard classifiers output point predictions or uncalibrated probabilities that silently fail under distribution shifts. This workflow:
1. Calibrates prediction sets with a finite-sample coverage guarantee ($1 - \alpha = 0.90$).
2. Monitors distribution shifts via two-sample KS tests across input features.
3. Tracks how prediction set size and empirical coverage respond when covariate drift occurs.

Reproduce on Renku
```bash
renku rerun results/metrics.json

