"""
explainability.py  –  SHAP-based explainability for the XGBoost forecasting model.

Design notes
------------
* Feature importance does NOT prove causation.
  SHAP values quantify each feature's marginal contribution to a single prediction
  relative to the model's baseline (expected) prediction. They do not identify
  physical or causal drivers; a high SHAP magnitude means the model relied heavily
  on that feature for this prediction, not that the feature physically caused the
  outcome.

* SHAP values show marginal contribution to a prediction, not physical cause.
  Correlated features, non-stationarity, and distributional shift all affect SHAP
  values in ways that are unintuitive if interpreted as causal mechanisms.

* SHAP is NOT a mandatory runtime dependency.
  All shap imports are wrapped in try/except so the rest of the system functions
  without it. When shap is unavailable, XGBoost's built-in feature importance
  (gain) is used as a fallback and a prominent warning is added.

* Isolation Forest is NOT supported by shap.TreeExplainer for per-prediction
  explanations. Use explain_isolation_forest() to get a clear "not_supported"
  result with guidance.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

try:
    import shap  # type: ignore
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    shap = None  # type: ignore

from utils import get_logger

logger = get_logger("explainability")

# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class ExplainabilityResult:
    """
    Container for explainability output.

    Fields
    ------
    model_name : str
        Human-readable name of the explained model.
    method : str
        One of "shap_tree", "shap_permutation",
        "feature_importance_fallback", or "not_supported".
    global_importances : dict[str, float]
        Feature name -> importance score, sorted descending.
        With SHAP this is mean |SHAP| across the sample.
        Without SHAP this is XGBoost gain.
    top_n_features : list[str]
        Top-N feature names by importance score.
    local_explanation : dict | None
        Per-prediction SHAP values: {feature_name: shap_value, ...}.
        None for global-only results.
    local_base_value : float | None
        SHAP expected value (baseline prediction) for a local explanation.
    local_predicted_value : float | None
        Model prediction for the explained sample.
    summary_text : str
        Human-readable summary of the explanation.
    warnings : list[str]
        Any caveats or degraded-mode notices.
    shap_available : bool
        Whether the shap library was importable at runtime.
    """

    model_name: str
    method: str
    global_importances: Dict[str, float] = field(default_factory=dict)
    top_n_features: List[str] = field(default_factory=list)
    local_explanation: Optional[Dict[str, float]] = None
    local_base_value: Optional[float] = None
    local_predicted_value: Optional[float] = None
    summary_text: str = ""
    warnings: List[str] = field(default_factory=list)
    shap_available: bool = SHAP_AVAILABLE


# ---------------------------------------------------------------------------
# Helper: create (and optionally cache) a TreeExplainer
# ---------------------------------------------------------------------------

def create_shap_explainer(model) -> Optional[object]:
    """
    Create a shap.TreeExplainer for *model*.

    Returns the explainer, or None if the shap library is unavailable or
    the model type is not supported.

    Parameters
    ----------
    model : trained XGBRegressor (or any tree model accepted by shap.TreeExplainer)

    Returns
    -------
    shap.TreeExplainer | None
    """
    if not SHAP_AVAILABLE:
        logger.debug("shap not available; cannot create TreeExplainer.")
        return None
    try:
        explainer = shap.TreeExplainer(model)
        return explainer
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not create shap.TreeExplainer: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Global explanation
# ---------------------------------------------------------------------------

def explain_xgboost_global(
    model,
    X_sample: Union[np.ndarray, pd.DataFrame],
    feature_names: List[str],
    top_n: int = 10,
) -> ExplainabilityResult:
    """
    Compute a global feature-importance explanation for a trained XGBRegressor.

    Parameters
    ----------
    model : trained XGBRegressor
    X_sample : np.ndarray or pd.DataFrame
        A representative sample of data (training or validation).
        Capped at 500 rows internally to keep computation tractable.
    feature_names : list[str]
        Names corresponding to columns of X_sample.
    top_n : int
        How many top features to include in top_n_features.

    Returns
    -------
    ExplainabilityResult
    """
    warnings: List[str] = []

    # --- sanitise input -------------------------------------------------------
    if isinstance(X_sample, pd.DataFrame):
        X_arr = X_sample.values
        if list(X_sample.columns) != feature_names:
            warnings.append(
                "feature_names argument does not match DataFrame column names; "
                "using feature_names argument as authoritative."
            )
    else:
        X_arr = np.asarray(X_sample)

    if X_arr.shape[0] > 500:
        logger.info("X_sample has %d rows; truncating to 500 for SHAP.", X_arr.shape[0])
        X_arr = X_arr[:500]
        warnings.append("X_sample was truncated to 500 rows for efficiency.")

    if X_arr.shape[1] != len(feature_names):
        warnings.append(
            f"X_sample has {X_arr.shape[1]} columns but {len(feature_names)} "
            "feature_names were provided. Results may be misaligned."
        )

    # --- compute importances --------------------------------------------------
    if SHAP_AVAILABLE:
        try:
            explainer = create_shap_explainer(model)
            if explainer is None:
                raise RuntimeError("TreeExplainer returned None.")

            shap_values = explainer.shap_values(X_arr)
            # shap_values shape: (n_samples, n_features)
            mean_abs = np.abs(shap_values).mean(axis=0)
            raw_importances = dict(zip(feature_names, mean_abs.tolist()))
            method = "shap_tree"
            importance_label = "mean |SHAP|"
        except Exception as exc:  # noqa: BLE001
            warnings.append(
                f"shap.TreeExplainer failed ({exc}); falling back to "
                "XGBoost built-in feature importance (gain). "
                "Values are not SHAP values."
            )
            raw_importances = _xgb_gain_importances(model, feature_names, warnings)
            method = "feature_importance_fallback"
            importance_label = "gain"
    else:
        warnings.append(
            "SHAP not available; using XGBoost built-in feature importance (gain). "
            "Values are not SHAP values."
        )
        raw_importances = _xgb_gain_importances(model, feature_names, warnings)
        method = "feature_importance_fallback"
        importance_label = "gain"

    # --- sort and select top-N ------------------------------------------------
    global_importances = dict(
        sorted(raw_importances.items(), key=lambda kv: kv[1], reverse=True)
    )
    top_n_features = list(global_importances.keys())[:top_n]

    top_str = ", ".join(
        f"{feat} ({global_importances[feat]:.4f})" for feat in top_n_features
    )
    summary_text = (
        f"Top {top_n} features by {importance_label}: {top_str}. "
        f"Method: {method}. "
        "Remember: importance scores reflect model reliance, not causation."
    )

    return ExplainabilityResult(
        model_name="XGBRegressor",
        method=method,
        global_importances=global_importances,
        top_n_features=top_n_features,
        local_explanation=None,
        local_base_value=None,
        local_predicted_value=None,
        summary_text=summary_text,
        warnings=warnings,
        shap_available=SHAP_AVAILABLE,
    )


# ---------------------------------------------------------------------------
# Local explanation (single prediction)
# ---------------------------------------------------------------------------

def explain_xgboost_local(
    model,
    x_single: Union[np.ndarray, pd.Series],
    feature_names: List[str],
    explainer=None,
) -> ExplainabilityResult:
    """
    Explain a single prediction from a trained XGBRegressor.

    Parameters
    ----------
    model : trained XGBRegressor
    x_single : 1-D array or pd.Series
        Feature values for one prediction instance.
    feature_names : list[str]
        Names corresponding to the features in x_single.
    explainer : shap.TreeExplainer or None
        Pre-computed explainer to avoid re-instantiation. Created internally
        if None and shap is available.

    Returns
    -------
    ExplainabilityResult
    """
    warnings: List[str] = []

    # --- normalise to 1-D numpy array ----------------------------------------
    if isinstance(x_single, pd.Series):
        x_arr = x_single.values.astype(float)
    else:
        x_arr = np.asarray(x_single, dtype=float).ravel()

    if len(x_arr) != len(feature_names):
        warnings.append(
            f"x_single has {len(x_arr)} values but {len(feature_names)} "
            "feature_names provided. Results may be misaligned."
        )

    x_2d = x_arr.reshape(1, -1)

    # --- model prediction ------------------------------------------------------
    try:
        predicted_value = float(model.predict(x_2d)[0])
    except Exception as exc:  # noqa: BLE001
        predicted_value = float("nan")
        warnings.append(f"model.predict failed: {exc}")

    # --- SHAP local explanation -----------------------------------------------
    if SHAP_AVAILABLE:
        try:
            if explainer is None:
                explainer = create_shap_explainer(model)
            if explainer is None:
                raise RuntimeError("TreeExplainer returned None.")

            sv = explainer.shap_values(x_2d)
            # sv shape may be (1, n_features) or (n_features,)
            sv_flat = np.asarray(sv).ravel()[: len(feature_names)]

            local_explanation = dict(zip(feature_names, sv_flat.tolist()))
            base_value = float(
                np.asarray(explainer.expected_value).ravel()[0]
                if hasattr(explainer.expected_value, "__len__")
                else explainer.expected_value
            )
            method = "shap_tree"

        except Exception as exc:  # noqa: BLE001
            warnings.append(
                f"shap local explanation failed ({exc}); falling back to "
                "scaled feature importance. Values are not SHAP values."
            )
            local_explanation, base_value = _local_fallback(
                model, x_arr, feature_names, predicted_value, warnings
            )
            method = "feature_importance_fallback"
    else:
        warnings.append(
            "SHAP not available; using scaled feature importance as local explanation proxy. "
            "Values are not SHAP values and do not sum to the prediction."
        )
        local_explanation, base_value = _local_fallback(
            model, x_arr, feature_names, predicted_value, warnings
        )
        method = "feature_importance_fallback"

    # --- summary for top 5 contributors --------------------------------------
    sorted_local = sorted(
        local_explanation.items(), key=lambda kv: abs(kv[1]), reverse=True
    )
    top5_str = "; ".join(
        f"{feat}: {val:+.4f}" for feat, val in sorted_local[:5]
    )
    summary_text = (
        f"Prediction: {predicted_value:.4f} "
        f"(base value: {base_value:.4f}). "
        f"Top 5 contributors: {top5_str}. "
        "Method: {method}. "
        "These are model contributions, not physical causes."
    ).replace("{method}", method)

    return ExplainabilityResult(
        model_name="XGBRegressor",
        method=method,
        global_importances={},
        top_n_features=[feat for feat, _ in sorted_local[:10]],
        local_explanation=local_explanation,
        local_base_value=base_value,
        local_predicted_value=predicted_value,
        summary_text=summary_text,
        warnings=warnings,
        shap_available=SHAP_AVAILABLE,
    )


# ---------------------------------------------------------------------------
# Isolation Forest – not supported
# ---------------------------------------------------------------------------

def explain_isolation_forest(
    model,
    X_sample: Union[np.ndarray, pd.DataFrame],
    feature_names: List[str],
) -> ExplainabilityResult:
    """
    Return a 'not_supported' ExplainabilityResult for Isolation Forest models.

    Isolation Forest uses random feature splits and does not have
    shap.TreeExplainer support suitable for per-prediction explanations.
    Use feature-level anomaly scores or per-sensor z-scores for
    interpretability instead.

    Parameters
    ----------
    model : IsolationForest (unused, accepted for API symmetry)
    X_sample : array-like (unused)
    feature_names : list[str]

    Returns
    -------
    ExplainabilityResult with method="not_supported"
    """
    explanation_text = (
        "Isolation Forest uses random feature splits and does not have "
        "SHAP TreeExplainer support suitable for per-prediction explanations. "
        "Use feature-level anomaly scores or per-sensor z-scores for "
        "interpretability instead."
    )
    warning_msg = (
        "explain_isolation_forest called: SHAP-based explanation is not "
        "available for Isolation Forest. The method field is 'not_supported'."
    )
    logger.warning(warning_msg)

    return ExplainabilityResult(
        model_name="IsolationForest",
        method="not_supported",
        global_importances={},
        top_n_features=[],
        local_explanation=None,
        local_base_value=None,
        local_predicted_value=None,
        summary_text=explanation_text,
        warnings=[warning_msg],
        shap_available=SHAP_AVAILABLE,
    )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _xgb_gain_importances(
    model, feature_names: List[str], warnings: List[str]
) -> Dict[str, float]:
    """Extract XGBoost built-in gain importances, handling shape mismatches."""
    try:
        fi = model.feature_importances_
        if len(fi) != len(feature_names):
            warnings.append(
                f"model.feature_importances_ length ({len(fi)}) != "
                f"len(feature_names) ({len(feature_names)}). "
                "Using positional alignment; names may be mismatched."
            )
            n = min(len(fi), len(feature_names))
            return dict(zip(feature_names[:n], fi[:n].tolist()))
        return dict(zip(feature_names, fi.tolist()))
    except AttributeError:
        warnings.append("model.feature_importances_ not available.")
        return {name: 0.0 for name in feature_names}


def _local_fallback(
    model,
    x_arr: np.ndarray,
    feature_names: List[str],
    predicted_value: float,
    warnings: List[str],
) -> tuple[Dict[str, float], float]:
    """
    Approximate local explanation using gain-importance weights scaled to the
    prediction magnitude. This is a crude proxy; values do not sum to the
    prediction and are NOT SHAP values.
    """
    try:
        fi = model.feature_importances_
        fi_sum = fi.sum()
        if fi_sum > 0:
            weights = fi / fi_sum
        else:
            weights = np.ones(len(fi)) / len(fi)
        # Scale by predicted value to give a rough signed contribution
        contributions = weights * predicted_value
        local_explanation = dict(zip(feature_names, contributions.tolist()))
        base_value = 0.0
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"Fallback local explanation failed: {exc}")
        local_explanation = {name: 0.0 for name in feature_names}
        base_value = 0.0

    warnings.append(
        "Local explanation uses gain-weighted prediction allocation, not SHAP. "
        "Values do not sum to the prediction delta and have no causal meaning."
    )
    return local_explanation, base_value
