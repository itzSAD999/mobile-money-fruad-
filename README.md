# E-LightGBM: Focal-Loss LightGBM with SHAP Pruning for Mobile-Money Fraud Detection (Ghana)

Engineered LightGBM variant for real-time mobile-money fraud detection under
extreme class imbalance. Two operations: (F) a fabricated focal-loss objective,
(R) removal of the bottom 30% of SHAP-ranked features.

Author: Osmond Abdul-Karim Woriwi (21034402), Dept. of Computer Science, KNUST.
Supervisor: Eric Opoku Osei.

## Data
- Public: IEEE-CIS Fraud Detection (Kaggle)
- Field: anonymised Ghanaian MoMo logs (under KNUST CHRPE clearance)

## Reproduce
1. pip install -r requirements.txt
2. Phase 1: lock baseline LightGBM (SEED=42)
3. Phase 2: train E-LightGBM (focal loss + SHAP pruning)
4. Phase 3: compare (AUC-PR, Macro F1, AUC-ROC, training time, size) + Wilcoxon

SEED = 42 throughout.
