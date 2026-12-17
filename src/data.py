"""Load, merge and clean the SmartBuild production data."""
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

# Columns known BEFORE production (machine settings + planned dimensions). Only these may be used to
# predict weight or defects; everything measured after production would leak the answer.
PRE_PRODUCTION_NUM = ["width", "height", "pressure", "karma", "modulation", "gear", "rotation_speed"]
PRE_PRODUCTION_CAT = ["ionizationclass", "FluxCompensation", "multideminsionality"]
POST_PRODUCTION = ["weight_in_kg", "weight_in_g", "error", "error_type", "Quality", "reflectionScore",
                   "distortion", "nicesness", "smartness", "roughness"]

# Plausibility rules: a value outside these ranges is a recording error, not a real product.
RULES = {
    "width_over_1000": lambda d: d["width"] > 1000,           # real widths are 31-200; bad rows hold 1e10
    "weight_over_1e7_kg": lambda d: d["weight_in_kg"] > 1e7,  # follows from the bad width
    "pressure_negative": lambda d: d["pressure"] < 0,         # -1 is a placeholder value
    "quality_negative": lambda d: d["Quality"] < 0,
}


def load(raw_dir: Path = RAW) -> pd.DataFrame:
    """Read both logs and join them: one row per produced item with the settings used for it."""
    prod = pd.read_csv(raw_dir / "production_log.csv")
    machine = pd.read_csv(raw_dir / "machine_settings_log.csv")
    df = prod.merge(machine, on="configuration_log_ID", how="inner", validate="one_to_one")
    assert len(df) == len(prod), "every production row must have exactly one machine setting"
    return df


def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count the rows each plausibility rule flags."""
    flags = pd.DataFrame({name: rule(df) for name, rule in RULES.items()})
    report = flags.sum().rename("rows_flagged").to_frame()
    report.loc["any_rule"] = flags.any(axis=1).sum()
    return report


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that break a plausibility rule and add the binary target."""
    bad = pd.concat([rule(df) for rule in RULES.values()], axis=1).any(axis=1)
    out = df.loc[~bad].copy()
    out["is_defect"] = (out["error"] == "yes").astype(int)
    return out.reset_index(drop=True)


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Pre-production feature matrix: numeric settings plus one-hot encoded categories."""
    X = pd.get_dummies(df[PRE_PRODUCTION_NUM + PRE_PRODUCTION_CAT], columns=PRE_PRODUCTION_CAT, drop_first=True)
    return X.astype(float)
