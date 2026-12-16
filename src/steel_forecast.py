"""
steel_forecast.py  –  Energy forecasting for the Steel Industry dataset.

Models trained
--------------
1. Persistence baseline  (y_hat = y_{t-1})
2. Seasonal-naive baseline  (y_hat = y_{t-96}, same time yesterday)
3. XGBoost regressor

Evaluation
----------
- Chronological train / val / test split (no shuffling, no leakage).
- Metrics: MAE, RMSE, MAPE (with zero-value safeguard).
- Actual-vs-predicted plot saved to reports/figures/steel/.
- Trained model and metadata saved to models/steel/.

Run standalone:
    python src/steel_forecast.py
"""

import json
import logging
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from xgboost import XGBRegressor

from config import (
    STEEL_TRAIN_FRAC, STEEL_VAL_FRAC, RANDOM_SEED,
    STEEL_MODELS_DIR, STEEL_REPORTS_DIR, STEEL_FIGS_DIR,
)
from steel_data import load_steel, chronological_split
from steel_features import build_features
from utils import get_logger, section, subsection, mae, rmse, mape_safe, ensure_dir, save_csv

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Baseline models
# ---------------------------------------------------------------------------

def persistence_forecast(y: pd.Series, lag: int = 1) -> pd.Series:
    """Predict using the value lag steps ago (persistence / naive)."""
    return y.shift(lag)


def seasonal_naive_forecast(y: pd.Series, season: int = 96) -> pd.Series:
    """Predict using the value season steps ago (same time yesterday for 15-min data)."""
    return y.shift(season)


# ---------------------------------------------------------------------------
# XGBoost model
# ---------------------------------------------------------------------------

XGBOOST_PARAMS = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 10,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "verbosity": 0,
}


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> XGBRegressor:
    """Train XGBoost with early stopping on validation MAE."""
    model = XGBRegressor(
        **XGBOOST_PARAMS,
        early_stopping_rounds=30,
        eval_metric="mae",
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    logger.info(
        "XGBoost trained. Best iteration: %d. Val MAE: %.4f",
        model.best_iteration,
        model.best_score,
    )
    return model


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def evaluate(name: str, actual: pd.Series, predicted: pd.Series) -> dict:
    """Compute MAE, RMSE, MAPE for one model on one split."""
    act = actual.values.astype(float)
    prd = predicted.values.astype(float) if hasattr(predicted, "values") else predicted.astype(float)

    # Align lengths (baselines may have fewer non-NaN rows)
    mask = ~(np.isnan(act) | np.isnan(prd))
    act, prd = act[mask], prd[mask]

    mae_val  = mae(act, prd)
    rmse_val = rmse(act, prd)
    mape_val, n_excl = mape_safe(act, prd, zero_threshold=0.1)

    result = {
        "model": name,
        "n_evaluated": int(mask.sum()),
        "mae": round(mae_val, 4),
        "rmse": round(rmse_val, 4),
        "mape": round(mape_val, 2) if not np.isnan(mape_val) else None,
        "mape_excluded_zeros": n_excl,
    }
    logger.info(
        "%-40s  MAE=%7.3f  RMSE=%7.3f  MAPE=%6.2f%%  (excl. %d zeros)",
        name, mae_val, rmse_val, mape_val if not np.isnan(mape_val) else -1, n_excl,
    )
    return result


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_actual_vs_predicted(
    actual: pd.Series,
    predictions: dict,  # {model_name: pd.Series}
    title: str,
    filename: str,
    n_points: int = 672,
) -> None:
    """
    Plot actual vs predicted for the last n_points of the test set.
    n_points = 672 → one week of 15-min data.
    """
    ensure_dir(STEEL_FIGS_DIR)
    fig, ax = plt.subplots(figsize=(14, 5))

    idx = actual.index[-n_points:]
    ax.plot(idx, actual[-n_points:], color="black", linewidth=1.5, label="Actual", zorder=5)

    colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]
    for (name, pred), color in zip(predictions.items(), colors):
        # Align pred to actual index
        aligned = pred.reindex(actual.index)
        ax.plot(idx, aligned[-n_points:], linewidth=1.0, alpha=0.8,
                linestyle="--", label=name, color=color)

    ax.set_title(title)
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("kWh / 15-min")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(STEEL_FIGS_DIR, filename)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    logger.info("Plot saved: %s", path)


def plot_residuals(actual: pd.Series, predicted: pd.Series,
                   model_name: str, filename: str) -> None:
    """Residual distribution histogram."""
    ensure_dir(STEEL_FIGS_DIR)
    residuals = actual.values - predicted.reindex(actual.index).values
    residuals = residuals[~np.isnan(residuals)]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(residuals, bins=60, color="#1565C0", edgecolor="white")
    axes[0].set_title(f"Residual Distribution – {model_name}")
    axes[0].set_xlabel("Actual – Predicted (kWh)")
    axes[0].set_ylabel("Count")
    axes[0].axvline(0, color="red", linewidth=1.5)

    axes[1].scatter(predicted.reindex(actual.index).values, residuals, s=1, alpha=0.3, color="#1565C0")
    axes[1].axhline(0, color="red", linewidth=1.5)
    axes[1].set_xlabel("Predicted (kWh)")
    axes[1].set_ylabel("Residual (kWh)")
    axes[1].set_title(f"Residuals vs Predicted – {model_name}")

    plt.tight_layout()
    path = os.path.join(STEEL_FIGS_DIR, filename)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    logger.info("Residual plot saved: %s", path)


# ---------------------------------------------------------------------------
# Model persistence
# ---------------------------------------------------------------------------

def save_model(model, name: str, metadata: dict) -> None:
    """Save XGBoost model (joblib) and JSON metadata."""
    ensure_dir(STEEL_MODELS_DIR)
    model_path = os.path.join(STEEL_MODELS_DIR, f"{name}.joblib")
    meta_path  = os.path.join(STEEL_MODELS_DIR, f"{name}_metadata.json")

    joblib.dump(model, model_path)
    metadata["saved_at"]   = datetime.now().isoformat()
    metadata["model_file"] = os.path.basename(model_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)

    logger.info("Model saved: %s", model_path)
    logger.info("Metadata  : %s", meta_path)


# ---------------------------------------------------------------------------
# Main forecasting pipeline
# ---------------------------------------------------------------------------

def run_forecasting() -> dict:
    """Train all models, evaluate, save artefacts, return results dict."""
    ensure_dir(STEEL_REPORTS_DIR)
    ensure_dir(STEEL_FIGS_DIR)
    ensure_dir(STEEL_MODELS_DIR)

    section("STEEL ENERGY FORECASTING  –  NEXORA SYNAPSE Phase 1")

    # ------------------------------------------------------------------
    # 1. Load data and build features
    # ------------------------------------------------------------------
    subsection("1. Loading and feature engineering")
    df = load_steel()
    X, y = build_features(df)
    logger.info("Feature matrix shape: %s", X.shape)

    # ------------------------------------------------------------------
    # 2. Chronological split
    # ------------------------------------------------------------------
    subsection("2. Chronological train / val / test split")
    n       = len(X)
    n_train = int(n * STEEL_TRAIN_FRAC)
    n_val   = int(n * STEEL_VAL_FRAC)
    n_test  = n - n_train - n_val

    X_train, y_train = X.iloc[:n_train],             y.iloc[:n_train]
    X_val,   y_val   = X.iloc[n_train:n_train+n_val], y.iloc[n_train:n_train+n_val]
    X_test,  y_test  = X.iloc[n_train+n_val:],        y.iloc[n_train+n_val:]

    logger.info("Train: %d  Val: %d  Test: %d", n_train, n_val, n_test)
    logger.info("Train: %s -> %s", y_train.index[0].date(), y_train.index[-1].date())
    logger.info("Val  : %s -> %s", y_val.index[0].date(),   y_val.index[-1].date())
    logger.info("Test : %s -> %s", y_test.index[0].date(),  y_test.index[-1].date())

    # ------------------------------------------------------------------
    # 3. Baseline forecasts
    # ------------------------------------------------------------------
    subsection("3. Baseline forecasts")
    # We use the full original kwh series for lag-based baselines
    kwh_full = df["kwh"]

    persist_pred   = persistence_forecast(kwh_full, lag=1)
    seasonal_pred  = seasonal_naive_forecast(kwh_full, season=96)

    # ------------------------------------------------------------------
    # 4. Train XGBoost
    # ------------------------------------------------------------------
    subsection("4. Training XGBoost")
    xgb_model = train_xgboost(X_train, y_train, X_val, y_val)

    xgb_train_pred = pd.Series(
        xgb_model.predict(X_train), index=X_train.index, name="xgb_train"
    )
    xgb_val_pred = pd.Series(
        xgb_model.predict(X_val), index=X_val.index, name="xgb_val"
    )
    xgb_test_pred = pd.Series(
        xgb_model.predict(X_test), index=X_test.index, name="xgb_test"
    )

    # ------------------------------------------------------------------
    # 5. Evaluate on TEST set
    # ------------------------------------------------------------------
    subsection("5. Evaluation on test set")
    results = []
    results.append(evaluate("Persistence (t-1)",   y_test, persist_pred.reindex(y_test.index)))
    results.append(evaluate("Seasonal naive (t-96)", y_test, seasonal_pred.reindex(y_test.index)))
    results.append(evaluate("XGBoost",             y_test, xgb_test_pred))

    results_df = pd.DataFrame(results).set_index("model")
    print("\nTest-set metrics:")
    print(results_df.to_string())

    # ------------------------------------------------------------------
    # 6. Save plots
    # ------------------------------------------------------------------
    subsection("6. Saving plots")
    plot_actual_vs_predicted(
        actual=y_test,
        predictions={
            "Persistence": persist_pred.reindex(y_test.index),
            "Seasonal naive": seasonal_pred.reindex(y_test.index),
            "XGBoost": xgb_test_pred,
        },
        title="Steel Energy Forecast – Last Week of Test Set",
        filename="09_forecast_comparison.png",
        n_points=672,
    )
    plot_residuals(y_test, xgb_test_pred, "XGBoost", "10_xgb_residuals.png")

    # Feature importance
    feat_imp = pd.Series(
        xgb_model.feature_importances_, index=X_train.columns
    ).sort_values(ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(10, 6))
    feat_imp[::-1].plot(kind="barh", ax=ax, color="#1565C0")
    ax.set_title("XGBoost Top-20 Feature Importances")
    ax.set_xlabel("Importance (gain)")
    plt.tight_layout()
    fimp_path = os.path.join(STEEL_FIGS_DIR, "11_feature_importance.png")
    plt.savefig(fimp_path, dpi=120, bbox_inches="tight")
    plt.close()
    logger.info("Feature importance plot saved.")

    # ------------------------------------------------------------------
    # 7. Save model and metadata
    # ------------------------------------------------------------------
    subsection("7. Saving model")
    metadata = {
        "model_name": "xgboost_steel_energy",
        "model_class": "XGBRegressor",
        "xgboost_params": XGBOOST_PARAMS,
        "best_iteration": int(xgb_model.best_iteration),
        "features": list(X_train.columns),
        "n_features": int(X_train.shape[1]),
        "train_period": [str(y_train.index[0].date()), str(y_train.index[-1].date())],
        "val_period":   [str(y_val.index[0].date()),   str(y_val.index[-1].date())],
        "test_period":  [str(y_test.index[0].date()),  str(y_test.index[-1].date())],
        "train_rows": n_train,
        "val_rows": n_val,
        "test_rows": n_test,
        "test_metrics": results_df.to_dict(),
    }
    save_model(xgb_model, "xgboost_steel_energy", metadata)

    # ------------------------------------------------------------------
    # 8. Save results CSV
    # ------------------------------------------------------------------
    save_csv(results_df, STEEL_REPORTS_DIR, "forecast_results.csv")
    logger.info("Forecast results saved.")

    return {
        "model": xgb_model,
        "results_df": results_df,
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val,     "y_val": y_val,
        "X_test": X_test,   "y_test": y_test,
        "xgb_test_pred": xgb_test_pred,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    out = run_forecasting()
    section("FORECASTING COMPLETE")
    print(out["results_df"].to_string())
