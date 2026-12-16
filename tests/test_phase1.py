"""
tests/test_phase1.py  –  Unit and integration tests for NEXORA SYNAPSE Phase 1.

Run:
    cd <project_root>
    python -m pytest tests/test_phase1.py -v

Tests cover:
  - Metric helpers (utils.py)
  - Steel data loading and schema (steel_data.py)
  - Feature engineering (steel_features.py)
  - Chronological split integrity (no leakage)
  - Peak-alert severity classification (steel_peak_alerts.py)
  - SKAB data loading and schema (skab_data.py)
  - Z-score detector (skab_anomaly.py)
  - Isolation Forest train/predict (skab_anomaly.py)
"""

import sys
import os
import numpy as np
import pandas as pd
import pytest

# Allow importing src modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# ---------------------------------------------------------------------------
# utils.py
# ---------------------------------------------------------------------------

class TestMetrics:
    def test_mae_simple(self):
        from utils import mae
        a = np.array([1.0, 2.0, 3.0])
        p = np.array([1.5, 2.5, 3.5])
        assert abs(mae(a, p) - 0.5) < 1e-9

    def test_rmse_simple(self):
        from utils import rmse
        a = np.array([0.0, 0.0])
        p = np.array([1.0, 1.0])
        assert abs(rmse(a, p) - 1.0) < 1e-9

    def test_mae_ignores_nan(self):
        from utils import mae
        a = np.array([1.0, np.nan, 3.0])
        p = np.array([2.0, 2.0,   4.0])
        assert abs(mae(a, p) - 1.0) < 1e-9

    def test_mape_excludes_zero(self):
        from utils import mape_safe
        # actual[0] = 0.05 < threshold 0.1 → should be excluded
        a = np.array([0.05, 2.0, 4.0])
        p = np.array([0.10, 2.0, 4.0])
        mape_val, n_excl = mape_safe(a, p, zero_threshold=0.1)
        assert n_excl == 1
        assert abs(mape_val - 0.0) < 1e-6  # remaining rows have 0 error

    def test_mape_all_zero(self):
        from utils import mape_safe
        a = np.array([0.0, 0.0, 0.0])
        p = np.array([1.0, 1.0, 1.0])
        mape_val, n_excl = mape_safe(a, p, zero_threshold=0.1)
        assert np.isnan(mape_val)
        assert n_excl == 3


# ---------------------------------------------------------------------------
# steel_data.py
# ---------------------------------------------------------------------------

class TestSteelData:
    @pytest.fixture(scope="class")
    def df(self):
        from steel_data import load_steel
        return load_steel()

    def test_shape(self, df):
        assert df.shape[0] == 35040, f"Expected 35040 rows, got {df.shape[0]}"

    def test_no_missing(self, df):
        numeric = ["kwh", "kvarh_lag", "kvarh_lead", "pf_lag", "pf_lead", "co2_t"]
        assert df[numeric].isna().sum().sum() == 0

    def test_monotonic_index(self, df):
        assert df.index.is_monotonic_increasing

    def test_derived_columns(self, df):
        assert "kw" in df.columns
        assert "hour" in df.columns
        assert "is_weekend" in df.columns
        assert "slot" in df.columns
        # kw = kwh / 0.25
        assert abs((df["kw"] - df["kwh"] / 0.25).abs().max()) < 1e-6

    def test_year_range(self, df):
        assert df.index.min().year == 2018
        # The midnight-timestamp fix shifts Dec 31 23:45 reading to 2019-01-01 00:00,
        # so the last row is legitimately 2019-01-01.
        assert df.index.max().year in (2018, 2019)

    def test_load_type_values(self, df):
        allowed = {"Light_Load", "Medium_Load", "Maximum_Load"}
        assert set(df["load_type"].unique()).issubset(allowed)


# ---------------------------------------------------------------------------
# steel_data.chronological_split
# ---------------------------------------------------------------------------

class TestChronologicalSplit:
    @pytest.fixture(scope="class")
    def splits(self):
        from steel_data import load_steel, chronological_split
        df = load_steel()
        return chronological_split(df, train_frac=0.70, val_frac=0.15)

    def test_no_overlap(self, splits):
        train, val, test = splits
        assert train.index.max() < val.index.min()
        assert val.index.max() < test.index.min()

    def test_sizes(self, splits):
        train, val, test = splits
        total = len(train) + len(val) + len(test)
        assert total == 35040 or total == 35040 - 672  # allow lag warm-up drop

    def test_chronological_order(self, splits):
        for split in splits:
            assert split.index.is_monotonic_increasing


# ---------------------------------------------------------------------------
# steel_features.py
# ---------------------------------------------------------------------------

class TestSteelFeatures:
    @pytest.fixture(scope="class")
    def Xy(self):
        from steel_data import load_steel
        from steel_features import build_features
        df = load_steel()
        return build_features(df)

    def test_no_nan_in_X(self, Xy):
        X, y = Xy
        assert X.isna().sum().sum() == 0

    def test_no_nan_in_y(self, Xy):
        X, y = Xy
        assert y.isna().sum() == 0

    def test_X_y_aligned(self, Xy):
        X, y = Xy
        assert list(X.index) == list(y.index)

    def test_lag_columns_present(self, Xy):
        X, _ = Xy
        for lag in [1, 96, 672]:
            assert f"kwh_lag{lag}" in X.columns, f"Missing lag column kwh_lag{lag}"

    def test_circular_features(self, Xy):
        X, _ = Xy
        # sin/cos encodings must be in [-1, 1]
        for col in ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]:
            assert col in X.columns
            assert X[col].between(-1.0, 1.0).all(), f"{col} out of [-1,1]"

    def test_fewer_rows_than_original(self, Xy):
        from steel_data import load_steel
        df = load_steel()
        X, _ = Xy
        # Feature rows must be <= original due to NaN drop from lags
        assert len(X) <= len(df)
        assert len(X) > 0


# ---------------------------------------------------------------------------
# steel_peak_alerts.py
# ---------------------------------------------------------------------------

class TestPeakAlerts:
    def test_normal_below_threshold(self):
        from steel_peak_alerts import classify_severity
        # 50% of P95 → NORMAL
        assert classify_severity(50.0, 100.0) == "NORMAL"

    def test_low_at_threshold(self):
        from steel_peak_alerts import classify_severity
        from config import PEAK_ALERT_LOW
        assert classify_severity(100.0 * PEAK_ALERT_LOW, 100.0) == "LOW"

    def test_medium(self):
        from steel_peak_alerts import classify_severity
        from config import PEAK_ALERT_MEDIUM
        assert classify_severity(100.0 * PEAK_ALERT_MEDIUM, 100.0) == "MEDIUM"

    def test_high(self):
        from steel_peak_alerts import classify_severity
        from config import PEAK_ALERT_HIGH
        assert classify_severity(100.0 * PEAK_ALERT_HIGH, 100.0) == "HIGH"

    def test_critical(self):
        from steel_peak_alerts import classify_severity
        from config import PEAK_ALERT_CRITICAL
        assert classify_severity(100.0 * PEAK_ALERT_CRITICAL, 100.0) == "CRITICAL"

    def test_zero_baseline(self):
        # Should not raise – returns NORMAL when baseline is 0
        from steel_peak_alerts import classify_severity
        result = classify_severity(10.0, 0.0)
        assert result == "NORMAL"


# ---------------------------------------------------------------------------
# skab_data.py
# ---------------------------------------------------------------------------

class TestSKABData:
    @pytest.fixture(scope="class")
    def df(self):
        from skab_data import load_all_skab
        return load_all_skab()

    def test_sensor_columns_present(self, df):
        from skab_data import SENSOR_COLS
        for col in SENSOR_COLS:
            assert col in df.columns, f"Missing column: {col}"

    def test_label_columns_present(self, df):
        assert "anomaly" in df.columns
        assert "changepoint" in df.columns

    def test_subset_column(self, df):
        expected = {"anomaly-free", "valve1", "valve2", "other"}
        assert set(df["subset"].unique()).issubset(expected)

    def test_anomaly_free_has_no_anomalies(self, df):
        af = df[df["subset"] == "anomaly-free"]
        assert af["anomaly"].sum() == 0

    def test_labelled_files_have_some_anomalies(self, df):
        labelled = df[df["subset"] != "anomaly-free"]
        assert labelled["anomaly"].sum() > 0

    def test_index_is_datetime(self, df):
        assert isinstance(df.index, pd.DatetimeIndex)

    def test_no_negative_sensor_values(self, df):
        # Accelerometer, Current, Flow, Temperature should all be non-negative
        # (Pressure can be near 0 but shouldn't be extreme negative)
        assert (df["acc1"] >= 0).all()
        assert (df["acc2"] >= 0).all()
        assert (df["curr"] >= 0).all()
        assert (df["flow"] >= 0).all()


# ---------------------------------------------------------------------------
# skab_anomaly.py – z-score
# ---------------------------------------------------------------------------

class TestZScoreDetector:
    def _make_train_test(self, seed=42):
        """Create synthetic normal train and mixed test data."""
        rng = np.random.default_rng(seed)
        n_train, n_test = 200, 100
        from skab_data import SENSOR_COLS
        train_data = {col: rng.normal(0, 1, n_train) for col in SENSOR_COLS}
        test_data  = {col: rng.normal(0, 1, n_test)  for col in SENSOR_COLS}
        # Inject a clear anomaly in the last 10 rows of acc1
        test_data["acc1"][-10:] += 20.0
        return pd.DataFrame(train_data), pd.DataFrame(test_data)

    def test_flags_clear_anomaly(self):
        from skab_anomaly import fit_zscore_baseline, predict_zscore
        train_df, test_df = self._make_train_test()
        params = fit_zscore_baseline(train_df)
        preds  = predict_zscore(test_df, params, threshold=3.0)
        # Last 10 rows should be flagged
        assert preds[-10:].sum() == 10

    def test_low_fp_on_normal(self):
        from skab_anomaly import fit_zscore_baseline, predict_zscore
        rng = np.random.default_rng(0)
        from skab_data import SENSOR_COLS
        data = {col: rng.normal(0, 1, 500) for col in SENSOR_COLS}
        df   = pd.DataFrame(data)
        params = fit_zscore_baseline(df.iloc[:300])
        preds  = predict_zscore(df.iloc[300:], params, threshold=3.0)
        # Expect < 5% FP on pure normal data at z>3
        fp_rate = preds.mean()
        assert fp_rate < 0.05, f"FP rate too high: {fp_rate:.3f}"


# ---------------------------------------------------------------------------
# skab_anomaly.py – Isolation Forest
# ---------------------------------------------------------------------------

class TestIsolationForest:
    def _make_data(self, seed=99):
        rng = np.random.default_rng(seed)
        from skab_data import SENSOR_COLS
        n_normal, n_anom = 300, 50
        normal_data = {col: rng.normal(0, 1, n_normal) for col in SENSOR_COLS}
        anom_data   = {col: rng.normal(10, 1, n_anom)  for col in SENSOR_COLS}  # very different
        normal_df   = pd.DataFrame(normal_data)
        anom_df     = pd.DataFrame(anom_data)
        anom_df["anomaly"] = 1
        normal_df["anomaly"] = 0
        # Combine as test set
        test_df = pd.concat([normal_df.iloc[200:], anom_df], ignore_index=True)
        return normal_df.iloc[:200], test_df

    def test_detects_well_separated_anomalies(self):
        from skab_anomaly import train_isolation_forest, predict_isolation_forest
        from sklearn.metrics import recall_score
        train_df, test_df = self._make_data()
        model, scaler = train_isolation_forest(train_df, contamination=0.1)
        preds = predict_isolation_forest(test_df, model, scaler)
        y_true = test_df["anomaly"].values.astype(int)
        rec = recall_score(y_true, preds, zero_division=0)
        # Anomalies are very well separated (mean shift of 10 sigma), expect near-perfect recall
        assert rec > 0.80, f"Recall too low on well-separated anomalies: {rec:.3f}"

    def test_output_is_binary(self):
        from skab_anomaly import train_isolation_forest, predict_isolation_forest
        train_df, test_df = self._make_data()
        model, scaler = train_isolation_forest(train_df)
        preds = predict_isolation_forest(test_df, model, scaler)
        assert set(np.unique(preds)).issubset({0, 1})


# ---------------------------------------------------------------------------
# Integration smoke test
# ---------------------------------------------------------------------------

class TestIntegrationSmoke:
    """
    Lightweight smoke tests: load data and run only the first few rows through
    each pipeline component.  These do NOT re-train the full model.
    """
    def test_steel_load_and_features(self):
        from steel_data import load_steel
        from steel_features import build_features
        df = load_steel()
        X, y = build_features(df)
        assert len(X) > 0
        assert X.shape[1] > 10

    def test_skab_load(self):
        from skab_data import load_all_skab
        df = load_all_skab()
        assert len(df) > 1000
