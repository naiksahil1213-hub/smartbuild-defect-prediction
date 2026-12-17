# Data

Two CSV files from the SmartBuild case (a fictional manufacturer) used in the Data Science & Machine Learning course
at Hochschule Furtwangen University.

| File | Rows | Content |
|---|---:|---|
| `raw/production_log.csv` | 10,000 | one row per produced item: dimensions, settings, measured results, defect flag and type |
| `raw/machine_settings_log.csv` | 10,000 | gear and rotation speed per configuration |

Join key: `configuration_log_ID` (one-to-one). 40 rows hold impossible values and are removed by the rules in
`src/data.py`.
