"""Build notebooks/smartbuild_analysis.ipynb (run it afterwards so the outputs are saved inside)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# SmartBuild: predicting product weight and defects before production

**Case:** SmartBuild (a fictional manufacturer) logs the machine settings and the outcome of 10,000 produced items.
A faulty item costs **€150** (machine wear and material); stopping an item before production costs only the raw
material, **€10**.

**Questions**
1. Can we predict an item's **weight** from the settings, before it is produced?
2. Can we predict whether an item will be **defective** before it is produced, and what is that worth?

**Answer in short:** weight follows an almost exact formula (width² × height, plus 30 t for ionisation class A).
Defects are driven by **one setting**: ionisation class B has a 90% defect rate, A and C about 5%. Three ML models
learn exactly this rule and nothing more, so the business recommendation is to change that setting, which cuts
defect costs from about €50,500 to €8,000 per 1,000 items.

Code: `src/` · numbers: `results/` · run everything: `python -m src.run_all`
""")

code(r"""
import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, display
from sklearn.model_selection import train_test_split
from src import data, weight, defects
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
""")

md(r"""
## 1. Data: two logs, one row per item

`production_log.csv` holds the item (dimensions, settings, measured results, defect flag); `machine_settings_log.csv`
holds two more settings (gear, rotation speed). They join one-to-one on `configuration_log_ID`.
""")

code(r"""
raw = data.load()
print(raw.shape)
raw.head(3)
""")

md(r"""
**Which columns may we use?** Only what is known **before** production: the dimensions and machine settings.
Weight, defect flag, defect type and the quality measurements (Quality, reflectionScore, distortion, nicesness,
smartness, roughness) are measured afterwards. Using them as inputs would leak the answer.
""")

code(r"""
pd.DataFrame({"known before production": [", ".join(data.PRE_PRODUCTION_NUM + data.PRE_PRODUCTION_CAT)],
              "measured after production (never used as input)": [", ".join(data.POST_PRODUCTION)]}).T
""")

md(r"""
## 2. Data quality: 40 impossible rows

`describe()` shows values no real product can have: a maximum width of 10,000,000,000 and weights up to 4.5 × 10²¹ kg,
next to negative pressure and negative quality scores. Left in, a handful of such rows dominates any squared-error
metric (RMSE values in the 10¹⁹ range). We check each rule separately.
""")

code(r"""
raw[["width", "pressure", "Quality", "weight_in_kg"]].describe().loc[["min", "50%", "max"]]
""")

code(r"""
data.quality_report(raw)
""")

md(r"""
**What we see:** two groups of 20 rows each: one with an impossible width (and therefore weight), one with
pressure −1 and negative quality. 40 rows (0.4%) are removed; 9,960 remain. One-third of the items are defective.
""")

code(r"""
df = data.clean(raw)
X = data.features(df)
print(f"{len(df):,} rows after cleaning · defect rate {df.is_defect.mean():.1%} · {X.shape[1]} input features")
# one split for both questions: 80% train, 20% test, stratified on the defect flag
tr, te = train_test_split(df.index, test_size=0.2, random_state=42, stratify=df.is_defect)
print(f"train {len(tr):,} · test {len(te):,}")
""")

md(r"""
The rows have no time order (the IDs are configurations, not dates), so a random stratified split is appropriate.
Models are compared with 5-fold cross-validation on the training rows; the test rows are used once at the end.

---
## 3. Q1 – Weight

We compare a mean baseline, linear regression on all settings, a random forest, and a **formula model**. The formula
came from the data: weight divided by width² × height is exactly 1.0 for ionisation classes B and C; for class A the
difference is a constant of about 30,000 kg. So the formula model is a linear regression on just two terms.
""")

code(r"""
F = weight.formula_terms(df)
w_scores, w_models = weight.evaluate(X.loc[tr], X.loc[te], F.loc[tr], F.loc[te], df.weight_in_kg.loc[tr], df.weight_in_kg.loc[te])
fm = w_models["formula_model"]
print(f"weight ≈ {fm.coef_[0]:.4f} × width² × height + {fm.coef_[1]:,.0f} kg × [class A] + {fm.intercept_:.0f} kg")
w_scores
""")

code(r"""
display(Image(str(ROOT / "figures/weight_actual_vs_predicted.png")))
""")

md(r"""
**What we see:** the random forest is good (error 1.1%), but the two-term formula is almost exact: mean error under
1 kg on items that weigh about 500 t. Finding the structure in the data beats a more complex model, and the formula
is something an engineer can check.

---
## 4. Q2 – Defects

### 4.1 One setting explains the defects
""")

code(r"""
display(Image(str(ROOT / "figures/defect_rate_by_ionization_class.png")))
df.groupby("ionizationclass").is_defect.agg(defect_rate="mean", items="size")
""")

md(r"""
That suggests a **rule baseline**: "ionisation class B → defect". Every model has to beat it.

### 4.2 Models vs the rule (5-fold cross-validation on the training rows)
""")

code(r"""
cv = defects.cross_validate(X.loc[tr], y := df.is_defect.loc[tr])
rule = pd.DataFrame([{"model": "rule_class_B", **defects.scores(y, defects.rule_baseline(df.loc[tr]))}])
pd.concat([rule, cv], ignore_index=True)
""")

md(r"""
### 4.3 Final check on the test rows
""")

code(r"""
pd.read_csv(ROOT / "results/defect_test.csv")
""")

code(r"""
s = json.load(open(ROOT / "results/summary.json"))
print("Do the models predict exactly what the rule predicts on the test rows?", s["models_equal_rule_on_test"])
print("Signal beyond the class (ROC AUC within each group, 0.5 = coin flip):", {k: round(v, 3) for k, v in s["auc_within_class"].items()})
pd.read_csv(ROOT / "results/confusion_matrix_best.csv", index_col=0)
""")

md(r"""
**What we see:** logistic regression, random forest and XGBoost all reach 93.8% accuracy and catch 91% of defects,
but they predict **exactly the same items as the one-line rule**. Within class B, and within classes A and C, the other
settings predict defects no better than chance (ROC AUC about 0.5). The remaining 10% / 5% of outcomes are noise as far
as this data can tell. A model adds complexity without adding information.

### 4.4 Can the defect *type* be predicted?
""")

code(r"""
e = s["error_type"]
print(f"classes: {e['classes']}")
print(f"random forest CV accuracy {e['rf_cv_accuracy']:.1%} vs {e['majority_class_share']:.1%} by always guessing the most common type")
""")

md(r"""
No: critical, minor and severe defects cannot be told apart from the settings.

---
## 5. What is it worth?

Per 1,000 items on the test rows, with the case costs (defect produced €150, item stopped early €10). Assumption:
stopping an item that would have been fine also costs its raw material (€10). The cost-optimal probability threshold
follows from the costs: stop an item when p × 150 > 10, i.e. p > 0.067.
""")

code(r"""
display(Image(str(ROOT / "figures/cost_per_1000_items.png")))
pd.read_csv(ROOT / "results/cost_policies.csv")
""")

md(r"""
**What we see:** stopping (or re-configuring) everything set to ionisation class B cuts the cost of defects from about
€50,500 to €8,000 per 1,000 items, a saving of about €42,500 or 84%. The model gives the same result; lowering its
threshold to the cost-optimal 0.067 stops 99 more good items for only 4 more defects caught and costs slightly more,
which again shows there is no extra signal to exploit. Even perfect foresight would only reach €3,400.

## 6. Conclusion

| Question | Result | Recommendation |
|---|---|---|
| Data quality | 40 impossible rows (0.4%) removed | add plausibility checks at data entry |
| Weight | formula width² × height (+30 t for class A), error < 1 kg | use the formula, not a black-box model |
| Defects | ionisation class B: 90% defects vs 5%; models add nothing beyond this | change class-B settings: about €42,500 saved per 1,000 items |
| Defect type | not predictable from the settings | collect other data (e.g. sensor readings during production) |

**Limitations:** fictional case data; the €10 cost of stopping a good item is an assumption; the remaining defects in
classes A and C may depend on factors that are not logged.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/smartbuild_analysis.ipynb")
print(len(cells), "cells")
