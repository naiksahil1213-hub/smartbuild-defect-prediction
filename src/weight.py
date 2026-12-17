"""Q1: predict product weight (kg) from pre-production settings."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

SEED = 42


def formula_terms(df: pd.DataFrame) -> pd.DataFrame:
    """The two terms the data analysis found: width^2 * height, and a flag for ionisation class A."""
    return pd.DataFrame({"w2h": df["width"] ** 2 * df["height"],
                         "class_A": (df["ionizationclass"] == "A").astype(float)}, index=df.index)


def models():
    return {
        "mean_baseline": None,
        "linear_all_settings": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1),
        "formula_model": LinearRegression(),   # fitted on formula_terms only
    }


def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {"MAE_kg": mean_absolute_error(y_true, y_pred),
            "RMSE_kg": np.sqrt(mean_squared_error(y_true, y_pred)),   # square root taken: this is RMSE, not MSE
            "MAPE_pct": float(np.mean(np.abs(y_true - y_pred) / y_true) * 100),
            "R2": r2_score(y_true, y_pred)}


def evaluate(X_train, X_test, F_train, F_test, y_train, y_test):
    """Fit every weight model on the training rows and score it on the test rows."""
    rows, fitted = [], {}
    for name, model in models().items():
        if model is None:
            pred = np.full(len(y_test), y_train.mean())
        elif name == "formula_model":
            model.fit(F_train, y_train); pred = model.predict(F_test)
        else:
            model.fit(X_train, y_train); pred = model.predict(X_test)
        fitted[name] = model
        rows.append({"model": name, **metrics(y_test, pred)})
    return pd.DataFrame(rows), fitted
