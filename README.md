# SmartBuild: predicting product weight and defects before production

Manufacturing analytics in Python: data-quality checks, regression, classification and a cost analysis on
10,000 production records of a fictional manufacturer, SmartBuild.

**Main findings**

- **Data quality:** 40 of 10,000 rows (0.4%) hold impossible values: widths of 10,000,000,000, weights up to
  4.5 × 10²¹ kg, and negative pressure and quality. Left in, they push RMSE values into the 10¹⁹ range. All 40 are removed by explicit plausibility rules.
- **Weight:** weight follows an almost exact formula: **width² × height, plus 30,000 kg for ionisation class A**.
  A two-term linear model has a mean error of **0.8 kg** on items of about 500 t. A random forest gets 5,626 kg.
- **Defects:** one machine setting drives the defects. **Ionisation class B has a 90.5% defect rate; classes A and C
  about 5%.** Logistic regression, random forest and XGBoost each reach 93.8% accuracy and catch 91% of defects,
  but they predict exactly the same items as the one-line rule "class B → defect". Within each group, the other
  settings predict defects no better than chance (ROC AUC 0.52 and 0.49).
- **Business value:** using the case costs (€150 per defective item produced, €10 per item stopped early), avoiding
  class-B settings cuts the cost of defects from **€50,527 to €8,032 per 1,000 items**, a saving of about **€42,500 (84%)**.

![Cost of defects per 1,000 items](figures/cost_per_1000_items.png)

## Results

**Q1 – Weight (test set, 1,992 items)**

| Model | MAE (kg) | RMSE (kg) | MAPE | R² |
|---|---:|---:|---:|---:|
| Mean baseline | 150,628 | 189,079 | 35.1% | −0.001 |
| Linear regression, all settings | 17,374 | 25,020 | 4.33% | 0.982 |
| Random forest | 5,626 | 9,153 | 1.12% | 0.998 |
| **Formula model** (width² × height, class A flag) | **0.8** | **1.0** | **0.0002%** | **1.000** |

**Q2 – Defects (test set, 1,992 items; 5-fold CV accuracy on the training rows: 92.8–93.8%)**

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Rule: ionisation class B → defect | 93.8% | 90.9% | 90.8% | 0.908 | – |
| Logistic regression | 93.8% | 90.9% | 90.8% | 0.908 | 0.934 |
| Random forest | 93.8% | 90.9% | 90.8% | 0.908 | 0.931 |
| XGBoost | 93.8% | 90.9% | 90.8% | 0.908 | 0.926 |

The defect *type* (critical / minor / severe) cannot be predicted from the settings: 33.1% CV accuracy, against 35.3%
for always guessing the most common type.

**Cost per 1,000 items (test set)**

| Policy | Defects caught | Defects missed | Good items stopped | Cost |
|---|---:|---:|---:|---:|
| Do nothing | 0 | 671 | 0 | €50,527 |
| Stop all class B | 609 | 62 | 61 | €8,032 |
| Model, threshold 0.5 | 609 | 62 | 61 | €8,032 |
| Model, cost-optimal threshold 0.067 | 613 | 58 | 160 | €8,248 |
| Perfect foresight (limit) | 671 | 0 | 0 | €3,368 |

**Recommendation:** change the class-B configuration rather than deploy a model. Use the weight formula for planning,
and add plausibility checks at data entry.

## Method

1. **Join** the production log and the machine-settings log one-to-one on `configuration_log_ID`.
2. **Clean** with four documented plausibility rules (`src/data.py`).
3. **Use only pre-production inputs**: dimensions and machine settings. Weight, defect flag and all quality
   measurements are recorded after production and would leak the answer.
4. **Split** 80/20, stratified on the defect flag (seed 42). The rows have no time order, so a random split is valid.
   Compare models with 5-fold CV on the training rows, then score them once on the test rows.
5. **Baselines first:** a mean baseline for weight, and the class-B rule for defects.
6. **Costs:** stop an item when p × €150 > €10, i.e. p > 0.067. Assumption: stopping an item that would have been
   fine costs its raw material (€10).

## Repository

```
data/raw/          production_log.csv, machine_settings_log.csv (case data, 2.7 MB)
src/data.py        load, join, plausibility rules, feature matrix
src/weight.py      weight models and metrics
src/defects.py     defect models, rule baseline, cross-validation, cost model
src/run_all.py     runs everything, writes results/ and figures/
notebooks/         smartbuild_analysis.ipynb – the analysis step by step, with outputs
results/           every number in this README (CSV + summary.json)
figures/           charts
tests/             8 checks on hand-made inputs
```

## Reproduce

```bash
pip install -r requirements.txt
python -m src.run_all        # about 30 seconds
pytest -q                    # 8 tests
```

## Limitations

- The data is a fictional teaching case; the defect pattern is cleaner than in a real plant.
- The €10 cost of stopping a good item is an assumption.
- Defects in classes A and C (about 5%) are not explained by the logged settings. Process data recorded during
  production would be needed.

## About

Personal project based on a case study from the Data Science & Machine Learning course at Hochschule Furtwangen
University (winter semester 2025/26).

Designed, supervised and validated by me; code written with AI coding assistance. See [docs/AI_USAGE.md](docs/AI_USAGE.md).

Sahil Naik · [GitHub](https://github.com/naiksahil1213-hub)
