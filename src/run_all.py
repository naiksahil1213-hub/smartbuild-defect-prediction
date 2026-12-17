"""Run the whole analysis and write every number to results/ and every chart to figures/.

    python -m src.run_all
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from src import data, defects, weight

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
NAVY, TEAL, AMBER, GREY, RED = "#14304A", "#0E6E63", "#E0A526", "#9A9A9A", "#B23A3A"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "axes.titleweight": "bold", "font.size": 11})


def main():
    RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    s = {}

    # ---- 1. data
    raw = data.load()
    data.quality_report(raw).to_csv(RES / "data_quality.csv")
    df = data.clean(raw)
    X = data.features(df)
    s["rows_raw"], s["rows_clean"], s["rows_removed"] = len(raw), len(df), len(raw) - len(df)
    s["defect_rate"] = df.is_defect.mean()

    rate = df.groupby("ionizationclass").is_defect.agg(["mean", "size"]).rename(columns={"mean": "defect_rate", "size": "items"})
    rate.to_csv(RES / "defect_rate_by_ionization_class.csv")
    s["defect_rate_by_class"] = rate.defect_rate.round(4).to_dict()

    # one split for both questions: 80% train, 20% test, stratified on the defect flag
    tr, te = train_test_split(df.index, test_size=0.2, random_state=42, stratify=df.is_defect)
    s["rows_train"], s["rows_test"] = len(tr), len(te)

    # ---- 2. weight (Q1)
    F = weight.formula_terms(df)
    w_scores, w_models = weight.evaluate(X.loc[tr], X.loc[te], F.loc[tr], F.loc[te],
                                         df.weight_in_kg.loc[tr], df.weight_in_kg.loc[te])
    w_scores.to_csv(RES / "weight_models.csv", index=False)
    fm = w_models["formula_model"]
    s["formula"] = {"coef_w2h": fm.coef_[0], "coef_class_A_kg": fm.coef_[1], "intercept_kg": fm.intercept_}
    s["weight_median_kg"] = df.weight_in_kg.median()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True, sharey=True)
    yt = df.weight_in_kg.loc[te] / 1000
    for ax, name, col in [(axes[0], "random_forest", AMBER), (axes[1], "formula_model", TEAL)]:
        Xin = F.loc[te] if name == "formula_model" else X.loc[te]
        ax.scatter(yt, w_models[name].predict(Xin) / 1000, s=5, alpha=0.4, color=col)
        ax.plot([yt.min(), yt.max()], [yt.min(), yt.max()], color="black", lw=0.8)
        r = w_scores.set_index("model").loc[name]
        ax.set_title(f"{name.replace('_', ' ')}: MAE {r.MAE_kg:,.0f} kg")
        ax.set_xlabel("actual weight (t)")
    axes[0].set_ylabel("predicted weight (t)")
    plt.tight_layout(); plt.savefig(FIG / "weight_actual_vs_predicted.png", dpi=130); plt.close()

    # ---- 3. defects (Q2)
    y = df.is_defect
    cv = defects.cross_validate(X.loc[tr], y.loc[tr])
    rule_tr = defects.rule_baseline(df.loc[tr])
    cv = pd.concat([pd.DataFrame([{"model": "rule_class_B", **defects.scores(y.loc[tr], rule_tr)}]), cv], ignore_index=True)
    cv.to_csv(RES / "defect_cv_train.csv", index=False)

    test_rows, fitted, probs = [], {}, {}
    rule_te = defects.rule_baseline(df.loc[te])
    test_rows.append({"model": "rule_class_B", **defects.scores(y.loc[te], rule_te)})
    for name, model in defects.models().items():
        model.fit(X.loc[tr], y.loc[tr]); fitted[name] = model
        probs[name] = model.predict_proba(X.loc[te])[:, 1]
        test_rows.append({"model": name, **defects.scores(y.loc[te], (probs[name] >= 0.5).astype(int), probs[name])})
    d_test = pd.DataFrame(test_rows); d_test.to_csv(RES / "defect_test.csv", index=False)

    best = cv.iloc[1:].sort_values("f1", ascending=False).model.iloc[0]   # chosen on CV, not on test
    s["best_defect_model"] = best
    cm = confusion_matrix(y.loc[te], (probs[best] >= 0.5).astype(int))
    pd.DataFrame(cm, index=["actual_ok", "actual_defect"], columns=["pred_ok", "pred_defect"]).to_csv(RES / "confusion_matrix_best.csv")

    imp = pd.Series(fitted["random_forest"].feature_importances_, index=X.columns).sort_values(ascending=False)
    imp.rename("importance").to_csv(RES / "feature_importance_rf.csv")

    # ---- 4. what is a prediction worth?
    policies = {
        "do_nothing": np.zeros(len(te)),
        "stop_all_class_B": rule_te,
        f"{best}_threshold_0.5": probs[best] >= 0.5,
        f"{best}_cost_threshold_{defects.COST_THRESHOLD:.3f}": probs[best] >= defects.COST_THRESHOLD,
        "perfect_foresight": y.loc[te].to_numpy(),
    }
    cost = pd.DataFrame([{"policy": k, **defects.cost_per_1000(y.loc[te], v)} for k, v in policies.items()])
    base = cost.set_index("policy").loc["do_nothing", "cost_eur_per_1000"]
    cost["saving_vs_do_nothing_eur_per_1000"] = base - cost.cost_eur_per_1000
    cost.to_csv(RES / "cost_policies.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 3.6))
    c = cost.iloc[::-1].copy()
    nice = {"do_nothing": "Do nothing", "stop_all_class_B": "Rule: stop class B",
            f"{best}_threshold_0.5": f"Model ({best.replace('_', ' ')})",
            f"{best}_cost_threshold_{defects.COST_THRESHOLD:.3f}": "Model, cost threshold 0.067",
            "perfect_foresight": "Perfect foresight (limit)"}
    c["policy"] = c.policy.map(nice)
    ax.barh(c.policy, c.cost_eur_per_1000, color=[GREY if p == "Do nothing" else NAVY if "foresight" in p else TEAL for p in c.policy])
    for yy, v in enumerate(c.cost_eur_per_1000): ax.text(v + 300, yy, f"€{v:,.0f}", va="center")
    ax.set_title("Cost of defects per 1,000 items (test set)"); ax.set_xlabel("EUR")
    plt.tight_layout(); plt.savefig(FIG / "cost_per_1000_items.png", dpi=130); plt.close()

    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(rate.index, rate.defect_rate * 100, color=[TEAL, RED, TEAL])
    for xx, v in enumerate(rate.defect_rate * 100): ax.text(xx, v + 1.5, f"{v:.1f}%", ha="center")
    ax.set_title("Defect rate by ionisation class"); ax.set_ylabel("% of items defective"); ax.set_ylim(0, 105)
    plt.tight_layout(); plt.savefig(FIG / "defect_rate_by_ionization_class.png", dpi=130); plt.close()

    # ---- 4b. is there any signal beyond the ionisation class? (ROC AUC 0.5 = coin flip)
    within = {}
    for label, grp in [("class_B", df.ionizationclass == "B"), ("class_A_and_C", df.ionizationclass != "B")]:
        d = df[grp]
        Xg = data.features(d).drop(columns=[c for c in X.columns if c.startswith("ionizationclass")], errors="ignore")
        within[label] = cross_val_score(RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1), Xg, d.is_defect,
                                        cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="roc_auc").mean()
    s["auc_within_class"] = within
    s["models_equal_rule_on_test"] = {n: bool(((probs[n] >= 0.5).astype(int) == rule_te).all()) for n in probs}

    # ---- 5. can the TYPE of defect be predicted?
    dd = df[df.is_defect == 1]
    Xd, yd = data.features(dd), dd.error_type
    acc = cross_val_score(RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1), Xd, yd,
                          cv=StratifiedKFold(5, shuffle=True, random_state=42))
    s["error_type"] = {"classes": yd.value_counts().to_dict(), "rf_cv_accuracy": acc.mean(),
                       "majority_class_share": yd.value_counts(normalize=True).max()}

    s["weight_models"] = w_scores.set_index("model").round(4).to_dict(orient="index")
    s["defect_test"] = d_test.set_index("model").round(4).to_dict(orient="index")
    s["cost_policies"] = cost.set_index("policy").round(1).to_dict(orient="index")
    json.dump(s, open(RES / "summary.json", "w"), indent=1, default=float)
    print(json.dumps(s, indent=1, default=float))


if __name__ == "__main__":
    main()
