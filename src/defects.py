"""Q2: predict before production whether an item will be defective, and what that is worth."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42

# Costs given in the case description
COST_DEFECT_PRODUCED = 150.0   # a faulty item that is produced: machine wear + material
COST_STOPPED_EARLY = 10.0      # an item stopped before production: raw material only
# Assumption (documented in the README): stopping an item that would have been fine also costs the
# raw material (EUR 10); the item is then remade.

# Flag an item when expected loss of producing it (p * 150) is above the cost of stopping it (10):
# p > 10 / 150 = 0.067. This is the cost-optimal threshold from decision theory, not a tuned value.
COST_THRESHOLD = COST_STOPPED_EARLY / COST_DEFECT_PRODUCED


def models():
    return {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
        "xgboost": XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.9,
                                 colsample_bytree=0.9, eval_metric="logloss", random_state=SEED, n_jobs=-1),
    }


def rule_baseline(df: pd.DataFrame) -> np.ndarray:
    """One-line rule found in the analysis: ionisation class B -> defect."""
    return (df["ionizationclass"] == "B").astype(int).to_numpy()


def scores(y_true, y_pred, y_prob=None) -> dict:
    out = {"accuracy": accuracy_score(y_true, y_pred), "precision": precision_score(y_true, y_pred),
           "recall": recall_score(y_true, y_pred), "f1": f1_score(y_true, y_pred)}
    out["roc_auc"] = roc_auc_score(y_true, y_prob) if y_prob is not None else np.nan
    return out


def cross_validate(X, y, folds: int = 5) -> pd.DataFrame:
    """5-fold stratified CV on the training rows: mean and spread of each metric per model."""
    cv = StratifiedKFold(folds, shuffle=True, random_state=SEED)
    rows = []
    for name, model in models().items():
        prob = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        fold_acc = [accuracy_score(y.iloc[te], (prob[te] >= 0.5).astype(int)) for _, te in cv.split(X, y)]
        rows.append({"model": name, **scores(y, (prob >= 0.5).astype(int), prob),
                     "accuracy_min_fold": min(fold_acc), "accuracy_max_fold": max(fold_acc)})
    return pd.DataFrame(rows)


def cost_per_1000(y_true, flagged) -> dict:
    """Expected cost per 1,000 items when the flagged items are stopped before production."""
    y_true, flagged = np.asarray(y_true), np.asarray(flagged).astype(bool)
    tp = int(((y_true == 1) & flagged).sum()); fn = int(((y_true == 1) & ~flagged).sum())
    fp = int(((y_true == 0) & flagged).sum())
    cost = tp * COST_STOPPED_EARLY + fn * COST_DEFECT_PRODUCED + fp * COST_STOPPED_EARLY
    return {"defects_caught": tp, "defects_missed": fn, "good_items_stopped": fp,
            "cost_eur_per_1000": cost / len(y_true) * 1000}
