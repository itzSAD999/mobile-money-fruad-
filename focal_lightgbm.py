"""
E-LightGBM: Focal-Loss LightGBM with SHAP-based feature pruning
for mobile-money fraud detection under extreme class imbalance.

Author: Osmond Abdul-Karim Woriwi (21034402), Dept. of Computer Science, KNUST.
Supervisor: Eric Opoku Osei.
"""
import numpy as np
import lightgbm as lgb
import shap
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score
from scipy.stats import wilcoxon

SEED = 42  # fixed throughout, never changed


# ---------- [F] FABRICATE: focal-loss objective ----------
def focal_loss_objective(gamma=2.0, alpha=0.85):
    """Returns a LightGBM-compatible (grad, hess) focal-loss objective."""
    def _obj(raw, dataset):
        y = dataset.get_label()
        p = 1.0 / (1.0 + np.exp(-raw))            # sigmoid
        pt = y * p + (1 - y) * (1 - p)            # prob of true class
        w = alpha * y + (1 - alpha) * (1 - y)     # class balance
        # focal loss down-weights easy (well-classified) negatives
        grad = w * ((1 - pt) ** gamma) * (p - y)
        hess = np.maximum(w * ((1 - pt) ** gamma) * p * (1 - p), 1e-6)
        return grad, hess
    return _obj


def base_params():
    return dict(
        num_leaves=64, max_depth=-1, learning_rate=0.05,
        n_estimators=1000, min_child_samples=100,
        feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=5,
        lambda_l1=1.0, lambda_l2=1.0, seed=SEED, verbosity=-1,
    )


# ---------- [R] REMOVE: drop bottom 30% SHAP-ranked features ----------
def shap_prune(model, X, keep_fraction=0.70):
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    sv = sv[1] if isinstance(sv, list) else sv
    importance = np.abs(sv).mean(axis=0)
    order = np.argsort(importance)[::-1]
    n_keep = max(1, int(len(order) * keep_fraction))
    return X.columns[order[:n_keep]].tolist()


def evaluate(y_true, raw):
    p = 1.0 / (1.0 + np.exp(-raw))
    return dict(
        auc_pr=average_precision_score(y_true, p),
        auc_roc=roc_auc_score(y_true, p),
        macro_f1=f1_score(y_true, (p > 0.5).astype(int), average="macro"),
    )


def run(X, y, engineered=True):
    """5-fold stratified CV. engineered=False -> locked baseline (Phase 1)."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = []
    for tr, te in skf.split(X, y):
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        dtr = lgb.Dataset(Xtr, label=ytr)
        fobj = focal_loss_objective() if engineered else None
        model = lgb.train(base_params(), dtr, fobj=fobj)
        if engineered:                       # SHAP pruning refit
            keep = shap_prune(model, Xtr)
            dtr2 = lgb.Dataset(Xtr[keep], label=ytr)
            model = lgb.train(base_params(), dtr2, fobj=focal_loss_objective())
            raw = model.predict(Xte[keep], raw_score=True)
        else:
            raw = model.predict(Xte, raw_score=True)
        scores.append(evaluate(yte, raw)["auc_pr"])
    return np.array(scores)


if __name__ == "__main__":
    # Phase 1: lock baseline | Phase 2: E-LightGBM | Phase 3: Wilcoxon compare
    # X, y = load_your_data()   # IEEE-CIS + Ghanaian MoMo field logs
    # base = run(X, y, engineered=False)
    # eng  = run(X, y, engineered=True)
    # print("dAUC-PR:", eng.mean() - base.mean())
    # print("Wilcoxon p:", wilcoxon(eng, base).pvalue)
    print("E-LightGBM pipeline ready. SEED =", SEED)
