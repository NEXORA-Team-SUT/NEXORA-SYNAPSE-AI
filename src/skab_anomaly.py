"""
skab_anomaly.py  –  Anomaly detection pipeline for the SKAB dataset.

Two detectors are implemented and evaluated:
1. Statistical baseline  – z-score on each sensor independently,
   combined by OR (flag if ANY sensor exceeds the threshold).
2. Isolation Forest       – multivariate, unsupervised.

Evaluation protocol
-------------------
For each anomaly-labelled file (valve1, valve2, other):
  - Train on the FIRST skab_normal_train_frac of the file (assumed normal).
  - Evaluate on the REMAINING rows (which contain the labelled anomalies).
  - This is chronological – no look-ahead.

Anomaly-free file is used for threshold calibration / training only.

Metrics: Precision, Recall, F1 (anomaly class), Confusion Matrix.
All metrics are computed with scikit-learn on binary 0/1 labels.

Run standalone:
    python src/skab_anomaly.py

Outputs
-------
models/skab/
    isolation_forest_<subset>_<file_id>.joblib
    isolation_forest_<subset>_<file_id>_metadata.json

reports/skab/
    anomaly_detection_results.csv
    skab_confusion_matrices.txt

reports/figures/skab/
    06_zscore_roc.png
    07_isolation_forest_scores.png
    08_confusion_matrix.png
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
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)
from sklearn.preprocessing import StandardScaler

from config import SKAB_IF_CONTAMINATION, SKAB_NORMAL_TRAIN_FRAC, SKAB_MODELS_DIR, SKAB_REPORTS_DIR, SKAB_FIGS_DIR, RANDOM_SEED, MAX_TRAIN_CONTAMINATION_PCT
from skab_data import load_all_skab, load_skab_subset, SENSOR_COLS, get_summary
from utils import get_logger, section, subsection, save_csv, ensure_dir

logger = get_logger(__name__)

Z_THRESHOLD = 3.0    # z-score threshold for the statistical baseline


# ---------------------------------------------------------------------------
# Statistical baseline detector
# ---------------------------------------------------------------------------

def fit_zscore_baseline(train_df: pd.DataFrame) -> dict:
    """Fit per-sensor mean and std on the training (normal) data."""
    params = {}
    for col in SENSOR_COLS:
        params[col] = {
            "mean": float(train_df[col].mean()),
            "std":  float(train_df[col].std()),
        }
    return params


def predict_zscore(df: pd.DataFrame, params: dict,
                   threshold: float = Z_THRESHOLD) -> np.ndarray:
    """
    Predict anomaly label (0/1) using z-score.
    A row is flagged if ANY sensor exceeds the threshold.
    """
    flags = np.zeros(len(df), dtype=int)
    for col in SENSOR_COLS:
        std = params[col]["std"]
        if std == 0:
            continue
        z = (df[col].values - params[col]["mean"]) / std
        flags |= (np.abs(z) > threshold).astype(int)
    return flags


# ---------------------------------------------------------------------------
# Isolation Forest
# ---------------------------------------------------------------------------

def train_isolation_forest(
    train_df: pd.DataFrame,
    contamination: float = SKAB_IF_CONTAMINATION,
) -> tuple[IsolationForest, StandardScaler]:
    """Fit a StandardScaler + Isolation Forest on training data."""
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[SENSOR_COLS].values)
    model   = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X_train)
    return model, scaler


def predict_isolation_forest(
    df: pd.DataFrame,
    model: IsolationForest,
    scaler: StandardScaler,
) -> np.ndarray:
    """
    Return binary anomaly labels (0=normal, 1=anomaly).
    IsolationForest.predict returns +1 for inliers, -1 for outliers.
    """
    X = scaler.transform(df[SENSOR_COLS].values)
    raw = model.predict(X)   # +1 normal, -1 anomaly
    return ((raw == -1)).astype(int)


def anomaly_scores_if(
    df: pd.DataFrame,
    model: IsolationForest,
    scaler: StandardScaler,
) -> np.ndarray:
    """Return raw anomaly scores (lower = more anomalous)."""
    X = scaler.transform(df[SENSOR_COLS].values)
    return model.score_samples(X)


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    model_name: str, file_label: str) -> dict:
    """Compute Precision, Recall, F1 and return a result dict."""
    n_pos  = int(y_true.sum())
    n_pred = int(y_pred.sum())

    if n_pos == 0:
        logger.info("[%s / %s] No positive labels – metrics set to N/A.", file_label, model_name)
        return {
            "file": file_label, "model": model_name,
            "precision": None, "recall": None, "f1": None,
            "n_true_anomaly": n_pos, "n_pred_anomaly": n_pred,
        }

    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)

    logger.info(
        "[%s / %s] Prec=%.3f  Rec=%.3f  F1=%.3f  "
        "(true_anom=%d  pred_anom=%d)",
        file_label, model_name, prec, rec, f1, n_pos, n_pred,
    )
    return {
        "file": file_label, "model": model_name,
        "precision": round(prec, 4),
        "recall":    round(rec, 4),
        "f1":        round(f1, 4),
        "n_true_anomaly": n_pos,
        "n_pred_anomaly": n_pred,
    }


# ---------------------------------------------------------------------------
# Save model artefacts
# ---------------------------------------------------------------------------

def save_if_model(model, scaler, subset, file_id, metadata):
    ensure_dir(SKAB_MODELS_DIR)
    stem = f"isolation_forest_{subset}_{file_id}"
    model_path  = os.path.join(SKAB_MODELS_DIR, f"{stem}.joblib")
    scaler_path = os.path.join(SKAB_MODELS_DIR, f"{stem}_scaler.joblib")
    meta_path   = os.path.join(SKAB_MODELS_DIR, f"{stem}_metadata.json")

    joblib.dump(model,  model_path)
    joblib.dump(scaler, scaler_path)
    metadata["saved_at"]    = datetime.now().isoformat()
    metadata["model_file"]  = os.path.basename(model_path)
    metadata["scaler_file"] = os.path.basename(scaler_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)


# ---------------------------------------------------------------------------
# Single-file evaluation
# ---------------------------------------------------------------------------

def evaluate_file(
    file_df: pd.DataFrame,
    subset: str,
    file_id: str,
    train_frac: float = SKAB_NORMAL_TRAIN_FRAC,
    save_model_flag: bool = True,
) -> list[dict]:
    """
    Train detectors on the first train_frac of one SKAB file,
    evaluate on the remainder.  Returns a list of metric dicts.
    """
    n       = len(file_df)
    n_train = max(50, int(n * train_frac))
    train   = file_df.iloc[:n_train]
    test    = file_df.iloc[n_train:]

    if len(test) == 0:
        logger.warning("[%s/%s] Not enough rows for test split.", subset, file_id)
        return []

    y_test     = test["anomaly"].values.astype(int)
    file_label = f"{subset}/{file_id}"
    results    = []

    # ------------------------------------------------------------------
    # Contamination check (OFFLINE evaluation only).
    # We use ground-truth anomaly labels to verify that the training
    # portion is predominantly normal data, as the protocol assumes.
    # In real-time inference there are no labels — this block must NOT
    # be executed in a production deployment.
    # ------------------------------------------------------------------
    contamination_warning: str | None = None
    if "anomaly" in train.columns:
        train_anom_count = int(train["anomaly"].sum())
        train_anom_rate  = train_anom_count / max(len(train), 1)

        if train_anom_rate > 0.50:
            # More than half of the training rows are anomalies — the
            # detector cannot learn a valid normality baseline.  Skip file.
            logger.error(
                "[%s/%s] SKIPPED: %.1f%% of training rows are anomalous "
                "(>50%% contamination).  Detector cannot learn a normal baseline.",
                subset, file_id, train_anom_rate * 100,
            )
            return []

        if train_anom_rate > MAX_TRAIN_CONTAMINATION_PCT:
            contamination_warning = (
                f"Training contamination {train_anom_rate * 100:.1f}% "
                f"exceeds MAX_TRAIN_CONTAMINATION_PCT "
                f"({MAX_TRAIN_CONTAMINATION_PCT * 100:.0f}%). "
                f"Detector performance may be degraded."
            )
            logger.warning(
                "[%s/%s] %s", subset, file_id, contamination_warning
            )

    # -- Z-score baseline --
    zparams    = fit_zscore_baseline(train)
    zpred      = predict_zscore(test, zparams, threshold=Z_THRESHOLD)
    z_result   = compute_metrics(y_test, zpred, "z-score", file_label)
    if contamination_warning:
        z_result["contamination_warning"] = contamination_warning
    results.append(z_result)

    # -- Isolation Forest --
    if_model, scaler = train_isolation_forest(train)
    if_pred          = predict_isolation_forest(test, if_model, scaler)
    if_result        = compute_metrics(y_test, if_pred, "IsolationForest", file_label)
    if contamination_warning:
        if_result["contamination_warning"] = contamination_warning
    results.append(if_result)

    if save_model_flag:
        meta = {
            "subset":       subset,
            "file_id":      file_id,
            "train_rows":   n_train,
            "test_rows":    len(test),
            "n_true_anom":  int(y_test.sum()),
            "features":     SENSOR_COLS,
            "contamination": SKAB_IF_CONTAMINATION,
            "train_frac":   train_frac,
        }
        save_if_model(if_model, scaler, subset, file_id, meta)

    return results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_scores_for_file(file_df, if_model, scaler, subset, file_id):
    """Plot anomaly scores and labels for one file."""
    n_train = max(50, int(len(file_df) * SKAB_NORMAL_TRAIN_FRAC))
    test    = file_df.iloc[n_train:]
    if len(test) == 0:
        return

    scores = anomaly_scores_if(test, if_model, scaler)
    fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    axes[0].plot(test.index, -scores, linewidth=0.7, color="#1565C0")
    axes[0].set_ylabel("Anomaly score\n(higher = more anomalous)")
    axes[0].set_title(f"SKAB Isolation Forest Scores – {subset}/{file_id}")
    axes[1].fill_between(test.index, test["anomaly"].values,
                          step="mid", alpha=0.6, color="red", label="true anomaly")
    axes[1].set_ylabel("anomaly label")
    axes[1].set_ylim(-0.1, 1.5)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    path = os.path.join(SKAB_FIGS_DIR, f"07_{subset}_{file_id}_if_scores.png")
    plt.savefig(path, dpi=100, bbox_inches="tight")
    plt.close()
    logger.info("IF score plot: %s", path)


def plot_confusion_matrix(y_true, y_pred, model_name, file_label, filename):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal", "Anomaly"]); ax.set_yticklabels(["Normal", "Anomaly"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix\n{model_name} – {file_label}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=14, color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    path = os.path.join(SKAB_FIGS_DIR, filename)
    plt.savefig(path, dpi=100, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_anomaly_detection() -> pd.DataFrame:
    """Run the full SKAB anomaly detection pipeline."""
    ensure_dir(SKAB_REPORTS_DIR)
    ensure_dir(SKAB_FIGS_DIR)
    ensure_dir(SKAB_MODELS_DIR)

    section("SKAB ANOMALY DETECTION  –  NEXORA SYNAPSE Phase 1")

    df_all = load_all_skab()
    all_results = []

    # Evaluate each labelled file
    labelled_subsets = ["valve1", "valve2", "other"]

    for subset in labelled_subsets:
        subsection(f"Subset: {subset}")
        subset_df = df_all[df_all["subset"] == subset]
        for file_id, file_df in subset_df.groupby("file_id"):
            logger.info("Processing %s/%s (%d rows, %.1f%% anomaly)",
                        subset, file_id, len(file_df), file_df["anomaly"].mean() * 100)
            results = evaluate_file(file_df, subset, str(file_id))
            all_results.extend(results)

    # Aggregate metrics
    section("AGGREGATED RESULTS")
    results_df = pd.DataFrame(all_results)
    print(results_df.to_string(index=False))

    # Mean metrics per model (excluding N/A rows)
    valid = results_df.dropna(subset=["f1"])
    agg = valid.groupby("model")[["precision", "recall", "f1"]].mean().round(4)
    print("\nMean metrics per model (across all labelled files):")
    print(agg.to_string())

    # Save results
    save_csv(results_df, SKAB_REPORTS_DIR, "anomaly_detection_results.csv")
    save_csv(agg,        SKAB_REPORTS_DIR, "anomaly_detection_aggregated.csv")

    # Confusion matrix for one representative file (valve1/0 for Isolation Forest)
    _make_summary_confusion_matrix(df_all, results_df)

    return results_df


def _make_summary_confusion_matrix(df_all, results_df):
    """Generate confusion matrix plot for valve1/0 as a representative example."""
    file_df = df_all[(df_all["subset"] == "valve1") & (df_all["file_id"] == "0")]
    if len(file_df) == 0:
        return

    n_train  = max(50, int(len(file_df) * SKAB_NORMAL_TRAIN_FRAC))
    train_df = file_df.iloc[:n_train]
    test_df  = file_df.iloc[n_train:]
    y_true   = test_df["anomaly"].values.astype(int)

    if_model, scaler = train_isolation_forest(train_df)
    if_pred          = predict_isolation_forest(test_df, if_model, scaler)
    zparams          = fit_zscore_baseline(train_df)
    zpred            = predict_zscore(test_df, zparams, Z_THRESHOLD)

    plot_confusion_matrix(y_true, if_pred, "Isolation Forest", "valve1/0",
                          "08_confusion_matrix_if_valve1_0.png")
    plot_confusion_matrix(y_true, zpred, "Z-score", "valve1/0",
                          "08_confusion_matrix_zscore_valve1_0.png")

    plot_scores_for_file(file_df, if_model, scaler, "valve1", "0")

    # Print classification report
    section("CLASSIFICATION REPORT – valve1/0 (representative)")
    print("--- Isolation Forest ---")
    print(classification_report(y_true, if_pred, target_names=["Normal", "Anomaly"], zero_division=0))
    print("--- Z-score ---")
    print(classification_report(y_true, zpred, target_names=["Normal", "Anomaly"], zero_division=0))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results = run_anomaly_detection()
    section("SKAB ANOMALY DETECTION COMPLETE")
    print(f"Results: {os.path.join(SKAB_REPORTS_DIR, 'anomaly_detection_results.csv')}")
