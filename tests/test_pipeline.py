"""Checks on small hand-made inputs, so the logic is verified independently of the real data."""
import numpy as np
import pandas as pd
import pytest

from src import data, defects, weight


def _rows(**over):
    base = dict(id=[1, 2], width=[100.0, 120.0], height=[40.0, 42.0], pressure=[100.0, 101.0],
                Quality=[96.0, 97.0], weight_in_kg=[400000.0, 604800.0], error=["no", "yes"],
                ionizationclass=["B", "B"])
    base.update(over)
    return pd.DataFrame(base)


def test_clean_drops_implausible_rows():
    df = _rows(width=[1e10, 120.0], weight_in_kg=[4e21, 604800.0])
    assert len(data.clean(df)) == 1


def test_clean_drops_negative_pressure_and_adds_target():
    out = data.clean(_rows(pressure=[-1.0, 101.0]))
    assert len(out) == 1 and out.is_defect.tolist() == [1]


def test_formula_terms():
    f = weight.formula_terms(_rows(ionizationclass=["A", "B"]))
    assert f.w2h.tolist() == [100.0 ** 2 * 40.0, 120.0 ** 2 * 42.0]
    assert f.class_A.tolist() == [1.0, 0.0]


def test_rmse_is_square_root_of_mse():
    m = weight.metrics([10.0, 20.0], [13.0, 16.0])          # errors 3 and 4
    assert m["MAE_kg"] == pytest.approx(3.5)
    assert m["RMSE_kg"] == pytest.approx(np.sqrt((9 + 16) / 2))


def test_cost_per_1000_by_hand():
    # 4 items: 2 defects (one caught, one missed), 1 good item stopped, 1 good item produced
    r = defects.cost_per_1000([1, 1, 0, 0], [1, 0, 1, 0])
    assert (r["defects_caught"], r["defects_missed"], r["good_items_stopped"]) == (1, 1, 1)
    assert r["cost_eur_per_1000"] == pytest.approx((10 + 150 + 10) / 4 * 1000)


def test_cost_threshold():
    assert defects.COST_THRESHOLD == pytest.approx(10 / 150)


def test_rule_baseline():
    assert defects.rule_baseline(pd.DataFrame({"ionizationclass": ["A", "B", "C"]})).tolist() == [0, 1, 0]


def test_real_data_merge_is_one_to_one():
    df = data.load()
    assert len(df) == 10000 and df.configuration_log_ID.is_unique
