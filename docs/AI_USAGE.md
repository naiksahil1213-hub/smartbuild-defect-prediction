# How AI was used

I designed the analysis, decided which questions to answer and which data may be used, and checked every result.
The code was written with an AI coding assistant.

What I decided and checked myself:

- that only pre-production data may be used as model input (no leakage from quality measurements);
- the plausibility rules for the 40 impossible rows;
- testing the rule "ionisation class B → defect" as a baseline before any model;
- that the models add nothing beyond that rule (identical test predictions, within-group ROC AUC about 0.5);
- the cost model and its assumption;
- every number in the README, which comes from `results/` produced by `python -m src.run_all`.
