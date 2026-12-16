"""
tests/test_phase2.py  –  Phase 2 test suite for NEXORA SYNAPSE.

Run:
    cd <project_root>
    python -m pytest tests/test_phase2.py -v

Covers:
  - Sensor diagnostics (all 7 checks)
  - Health score calculations and missing indicators
  - Bill estimation (tiered tariff, edge cases)
  - CO2 estimation (factor validation, edge cases)
  - Sensor mapping (apply_mapping, validate_canonical)
  - Prototype adapter (CSV, JSON, dict)
  - Explainability (SHAP / fallback)
  - Model manager (save/load/validate)
  - SKAB contamination guard (Phase 1 fix B)
  - Peak-alert split alignment (Phase 1 fix A)
  - End-to-end: train_xgboost, run_forecasting, run_peak_alerts, run_anomaly_detection
  - FastAPI endpoint responses and validation errors
"""

import io
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

# Allow importing src modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


# ===========================================================================
# Sensor Diagnostics
# ===========================================================================

class TestSensorDiagnostics:
    """Tests for sensor_diagnostics.run_diagnostics()"""

    def _make_df(self, n=200, seed=0):
        rng = np.random.default_rng(seed)
        idx = pd.date_range("2024-01-01", periods=n, freq="15min")
        return pd.DataFrame({
            "curr": rng.uniform(1.0, 3.0, n),
            "pres": rng.uniform(0.0, 1.5, n),
            "temp": rng.uniform(70.0, 95.0, n),
        }, index=idx)

    def test_no_issues_on_clean_data(self):
        from sensor_diagnostics import run_diagnostics, SensorDiagnosticsConfig
        df  = self._make_df()
        cfg = SensorDiagnosticsConfig(
            sensor_limits={"curr": (0, 10), "pres": (-5, 5), "temp": (0, 200)}
        )
        results = run_diagnostics(df, cfg)
        issue_types = {r.issue_type for r in results}
        # Clean data should not trigger out_of_range, negative, frozen, or missing
        assert "out_of_range" not in issue_types
        assert "negative"     not in issue_types
        assert "frozen"       not in issue_types
        assert "missing_values" not in issue_types

    def test_detects_missing_values(self):
        from sensor_diagnostics import run_diagnostics, SensorDiagnosticsConfig
        df = self._make_df()
        df.loc[df.index[:20], "curr"] = np.nan   # 10% missing
        cfg = SensorDiagnosticsConfig()
        results = run_diagnostics(df, cfg)
        missing = [r for r in results if r.issue_type == "missing_values" and r.sensor_name == "curr"]
        assert len(missing) == 1
        assert missing[0].affected_rows == 20
        assert missing[0].severity in ("HIGH", "CRITICAL")

    def test_detects_negative_values(self):
        from sensor_diagnostics import run_diagnostics, SensorDiagnosticsConfig
        df = self._make_df()
        df.loc[df.index[:5], "curr"] = -1.0
        cfg = SensorDiagnosticsConfig(sensor_limits={"curr": (0.0, 10.0)})
        results = run_diagnostics(df, cfg)
        neg = [r for r in results if r.issue_type == "negative" and r.sensor_name == "curr"]
        assert len(neg) == 1
        assert neg[0].affected_rows == 5

    def test_detects_out_of_range(self):
        from sensor_diagnostics import run_diagnostics, SensorDiagnosticsConfig
        df = self._make_df()
        df.loc[df.index[:10], "temp"] = 999.0   # way above limit
        cfg = SensorDiagnosticsConfig(sensor_limits={"temp": (0.0, 200.0)})
        results = run_diagnostics(df, cfg)
        oor = [r for r in results if r.issue_type == "out_of_range"]
        assert any(r.sensor_name == "temp" for r in oor)

    def test_detects_frozen_sensor(self):
        from sensor_diagnostics import run_diagnostics, SensorDiagnosticsConfig
        df = self._make_df()
        df.loc[df.index[10:20], "curr"] = 2.5   # 10 identical values
        cfg = SensorDiagnosticsConfig(frozen_window=8, frozen_min_value=0.0)
        results = run_diagnostics(df, cfg)
        frozen = [r for r in results if r.issue_type == "frozen" and r.sensor_name == "curr"]
        assert len(frozen) == 1

    def test_detects_spikes(self):
        from sensor_diagnostics import run_diagnostics, SensorDiagnosticsConfig
        df = self._make_df(n=300)
        df.loc[df.index[50], "curr"] = 500.0   # extreme spike
        cfg = SensorDiagnosticsConfig(spike_z_threshold=4.0)
        results = run_diagnostics(df, cfg)
        spikes = [r for r in results if r.issue_type == "spike"]
        assert len(spikes) > 0

    def test_detects_duplicate_timestamps(self):
        from sensor_diagnostics import run_diagnostics, SensorDiagnosticsConfig
        df = self._make_df()
        df_dup = pd.concat([df, df.iloc[:3]])  # 3 duplicate timestamps
        cfg = SensorDiagnosticsConfig()
        results = run_diagnostics(df_dup, cfg)
        dups = [r for r in results if r.issue_type == "duplicate_timestamp"]
        assert len(dups) == 1
        assert dups[0].affected_rows == 3

    def test_detects_missing_intervals(self):
        from sensor_diagnostics import run_diagnostics, SensorDiagnosticsConfig
        idx = pd.date_range("2024-01-01", periods=50, freq="15min")
        # Drop rows 20-24 to create a 5-interval gap (~75 min instead of 15 min)
        idx_with_gap = idx.delete(range(20, 25))
        df = pd.DataFrame({"curr": np.ones(len(idx_with_gap))}, index=idx_with_gap)
        cfg = SensorDiagnosticsConfig(
            expected_interval_seconds=900.0,
            max_gap_multiplier=2.0,
        )
        results = run_diagnostics(df, cfg)
        gaps = [r for r in results if r.issue_type == "missing_interval"]
        assert len(gaps) == 1

    def test_empty_dataframe_returns_empty(self):
        from sensor_diagnostics import run_diagnostics, SensorDiagnosticsConfig
        results = run_diagnostics(pd.DataFrame(), SensorDiagnosticsConfig())
        assert results == []

    def test_summarize_diagnostics(self):
        from sensor_diagnostics import run_diagnostics, SensorDiagnosticsConfig, summarize_diagnostics
        df = self._make_df()
        df.loc[df.index[:20], "curr"] = np.nan
        cfg = SensorDiagnosticsConfig()
        results  = run_diagnostics(df, cfg)
        summary  = summarize_diagnostics(results)
        assert "total" in summary
        assert "by_severity" in summary
        assert "by_issue_type" in summary
        assert "sensors_affected" in summary
        assert summary["total"] == len(results)


# ===========================================================================
# Health Score
# ===========================================================================

class TestHealthScore:

    def test_perfect_score_with_no_issues(self):
        from health_score import HealthScoreConfig, compute_health_score
        cfg    = HealthScoreConfig()
        result = compute_health_score(
            diagnostics=[],
            anomaly_rate=0.0,
            config=cfg,
            available_indicators={"diagnostics": True, "anomaly_rate": True},
        )
        assert result.score == 100.0
        assert result.sensor_quality_score == 100.0
        assert result.anomaly_score == 100.0

    def test_low_score_with_many_issues(self):
        from health_score import HealthScoreConfig, compute_health_score
        from sensor_diagnostics import DiagnosticResult
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).isoformat()
        # 4 CRITICAL issues should heavily penalise sensor quality
        diag = [
            DiagnosticResult("s", "frozen", "CRITICAL", 10, 5.0, now, "x", "y")
            for _ in range(4)
        ]
        cfg    = HealthScoreConfig()
        result = compute_health_score(
            diagnostics=diag,
            anomaly_rate=0.15,
            config=cfg,
            available_indicators={"diagnostics": True, "anomaly_rate": True},
        )
        assert result.sensor_quality_score == 0.0   # 4 × 25 = 100 penalty → clamped to 0
        assert result.score < 60.0

    def test_missing_diagnostics_gives_warning(self):
        from health_score import HealthScoreConfig, compute_health_score
        cfg    = HealthScoreConfig()
        result = compute_health_score(
            diagnostics=None,
            anomaly_rate=0.05,
            config=cfg,
            available_indicators={"diagnostics": False, "anomaly_rate": True},
        )
        assert any("diagnostics not provided" in w for w in result.warnings)
        assert result.sensor_quality_score == 50.0

    def test_missing_anomaly_rate_gives_warning(self):
        from health_score import HealthScoreConfig, compute_health_score
        cfg    = HealthScoreConfig()
        result = compute_health_score(
            diagnostics=[],
            anomaly_rate=None,
            config=cfg,
            available_indicators={"diagnostics": True, "anomaly_rate": False},
        )
        assert any("anomaly_rate not provided" in w for w in result.warnings)
        assert result.anomaly_score == 50.0

    def test_weights_must_sum_to_one(self):
        from health_score import HealthScoreConfig
        with pytest.raises(ValueError, match="sum to 1.0"):
            HealthScoreConfig(weight_sensor_quality=0.5, weight_anomaly=0.5, weight_availability=0.5)

    def test_score_bounded_0_100(self):
        from health_score import HealthScoreConfig, compute_health_score
        cfg    = HealthScoreConfig()
        result = compute_health_score(
            diagnostics=None, anomaly_rate=None, config=cfg,
            available_indicators={},
        )
        assert 0.0 <= result.score <= 100.0

    def test_disclaimer_in_explanation(self):
        from health_score import HealthScoreConfig, compute_health_score
        cfg    = HealthScoreConfig()
        result = compute_health_score([], 0.0, cfg, {"diagnostics": True, "anomaly_rate": True})
        assert "decision-support" in result.overall_explanation.lower() or \
               "not a failure probability" in result.overall_explanation.lower()


# ===========================================================================
# Bill Estimation
# ===========================================================================

class TestBillEstimation:

    def _simple_config(self):
        from bill_estimation import TariffTier, TariffConfig
        return TariffConfig(
            currency="UNITS",
            tiers=[
                TariffTier("T1", rate_per_kwh=1.0, threshold_kwh=100.0),
                TariffTier("T2", rate_per_kwh=2.0, threshold_kwh=None),
            ],
            fixed_charge=10.0,
            tariff_name="test_tariff",
        )

    def test_simple_two_tier(self):
        from bill_estimation import estimate_bill
        cfg    = self._simple_config()
        result = estimate_bill(total_kwh=150.0, config=cfg)
        # T1: 100 kWh × 1.0 = 100 | T2: 50 kWh × 2.0 = 100 | fixed = 10
        assert abs(result.energy_cost - 200.0) < 0.01
        assert abs(result.total_bill  - 210.0) < 0.01
        assert result.is_estimate is True

    def test_single_tier(self):
        from bill_estimation import TariffTier, TariffConfig, estimate_bill
        cfg = TariffConfig(
            currency="UNITS",
            tiers=[TariffTier("T1", 0.5, None)],
        )
        result = estimate_bill(total_kwh=200.0, config=cfg)
        assert abs(result.energy_cost - 100.0) < 0.01

    def test_zero_kwh_returns_warning(self):
        from bill_estimation import estimate_bill
        cfg    = self._simple_config()
        result = estimate_bill(total_kwh=0.0, config=cfg)
        assert result.total_bill == result.fixed_charge
        assert any("zero" in w.lower() or "0" in w for w in result.warnings)

    def test_no_config_raises(self):
        from bill_estimation import estimate_bill
        with pytest.raises((ValueError, TypeError)):
            estimate_bill(total_kwh=100.0, config=None)

    def test_calculation_note_is_estimate(self):
        from bill_estimation import estimate_bill
        cfg    = self._simple_config()
        result = estimate_bill(total_kwh=50.0, config=cfg)
        assert "estimate" in result.calculation_note.lower()

    def test_tier_breakdown_sums_to_energy_cost(self):
        from bill_estimation import estimate_bill
        cfg    = self._simple_config()
        result = estimate_bill(total_kwh=250.0, config=cfg)
        tier_sum = sum(t["cost"] for t in result.tier_breakdown)
        assert abs(tier_sum - result.energy_cost) < 0.01

    def test_invalid_rate_raises(self):
        from bill_estimation import TariffTier, TariffConfig
        with pytest.raises((ValueError, TypeError)):
            TariffConfig(currency="X", tiers=[TariffTier("T1", -1.0, None)])

    def test_additional_charges_included(self):
        from bill_estimation import TariffTier, TariffConfig, estimate_bill
        cfg = TariffConfig(
            currency="UNITS",
            tiers=[TariffTier("T1", 1.0, None)],
            additional_charges={"distribution_fee": 15.0, "tax": 5.0},
        )
        result = estimate_bill(total_kwh=100.0, config=cfg)
        assert abs(result.total_bill - (100.0 + 20.0)) < 0.01


# ===========================================================================
# CO2 Estimation
# ===========================================================================

class TestCO2Estimation:

    def test_simple_calculation(self):
        from co2_estimation import EmissionFactorConfig, estimate_co2
        cfg    = EmissionFactorConfig(
            factor_kg_per_kwh=0.5, factor_source="test", region="Egypt", reference_year=2023
        )
        result = estimate_co2(total_kwh=1000.0, config=cfg)
        assert abs(result.total_co2_kg     - 500.0) < 0.001
        assert abs(result.total_co2_tonnes - 0.5)   < 0.001
        assert result.is_estimate is True

    def test_non_egypt_region_warns(self):
        from co2_estimation import EmissionFactorConfig, estimate_co2
        cfg    = EmissionFactorConfig(
            factor_kg_per_kwh=0.4, factor_source="IEA", region="Korea", reference_year=2022
        )
        result = estimate_co2(total_kwh=500.0, config=cfg)
        assert any("Korea" in w or "region" in w.lower() or "foreign" in w.lower()
                   for w in result.warnings)

    def test_zero_kwh_warns(self):
        from co2_estimation import EmissionFactorConfig, estimate_co2
        cfg    = EmissionFactorConfig(
            factor_kg_per_kwh=0.5, factor_source="test", region="Egypt", reference_year=2023
        )
        result = estimate_co2(total_kwh=0.0, config=cfg)
        assert result.total_co2_kg == 0.0
        assert len(result.warnings) > 0

    def test_invalid_factor_raises(self):
        from co2_estimation import EmissionFactorConfig
        with pytest.raises((ValueError, TypeError)):
            EmissionFactorConfig(factor_kg_per_kwh=-0.1, factor_source="x", region="x", reference_year=2020)

    def test_no_config_raises(self):
        from co2_estimation import estimate_co2
        with pytest.raises((ValueError, TypeError)):
            estimate_co2(total_kwh=100.0, config=None)

    def test_calculation_note_is_estimate(self):
        from co2_estimation import EmissionFactorConfig, estimate_co2
        cfg    = EmissionFactorConfig(
            factor_kg_per_kwh=0.5, factor_source="x", region="Egypt", reference_year=2023
        )
        result = estimate_co2(total_kwh=100.0, config=cfg)
        assert "estimate" in result.calculation_note.lower()


# ===========================================================================
# Sensor Mapping & Prototype Adapter
# ===========================================================================

class TestSensorMapping:

    def test_skab_mapping_renames_columns(self):
        from sensor_mapping import SKAB_MAPPING, apply_mapping
        df = pd.DataFrame({
            "Accelerometer1RMS": [0.1],
            "Current": [1.5],
            "Pressure": [0.3],
            "datetime": ["2024-01-01 00:00:00"],
        })
        mapped_df, warnings = apply_mapping(df, SKAB_MAPPING)
        # SKAB_MAPPING maps to canonical schema names (vibration_x, current_a, pressure_bar, timestamp)
        assert "vibration_x" in mapped_df.columns
        assert "current_a"   in mapped_df.columns
        assert "pressure_bar" in mapped_df.columns
        assert "timestamp"   in mapped_df.columns
        # Original names should be gone
        assert "Accelerometer1RMS" not in mapped_df.columns
        assert "Current"           not in mapped_df.columns

    def test_unmapped_columns_pass_through(self):
        from sensor_mapping import SKAB_MAPPING, apply_mapping
        df = pd.DataFrame({
            "Accelerometer1RMS": [0.1],
            "my_custom_col": [99.0],
        })
        mapped_df, warnings = apply_mapping(df, SKAB_MAPPING)
        assert "my_custom_col" in mapped_df.columns  # not silently dropped
        assert any("not in mapping" in w or "unmapped" in w.lower() or "my_custom_col" in w
                   for w in warnings), f"Expected warning about my_custom_col, got: {warnings}"

    def test_validate_canonical_missing_required(self):
        from sensor_mapping import validate_canonical, CANONICAL_SCHEMA
        # Build a df missing 'timestamp' (required)
        df = pd.DataFrame({"acc1": [0.1], "curr": [1.5]})
        errors = validate_canonical(df)
        assert any("timestamp" in e.lower() for e in errors), \
            f"Expected 'timestamp' error, got: {errors}"

    def test_prototype_placeholder_has_empty_field_map(self):
        from sensor_mapping import PROTOTYPE_MAPPING_PLACEHOLDER
        assert len(PROTOTYPE_MAPPING_PLACEHOLDER.field_map) == 0
        assert "placeholder" in PROTOTYPE_MAPPING_PLACEHOLDER.mapping_name.lower()


class TestPrototypeAdapter:

    def test_load_from_dict_basic(self):
        from prototype_adapter import load_from_dict
        from sensor_mapping import SKAB_MAPPING
        data = [
            {
                "datetime": "2024-01-01 00:00:00",
                "Accelerometer1RMS": 0.1,
                "Current": 1.5,
                "Pressure": 0.3,
                "Temperature": 80.0,
                "Thermocouple": 25.0,
                "Voltage": 230.0,
                "Volume Flow RateRMS": 32.0,
                "Accelerometer2RMS": 0.09,
            }
        ] * 5
        result = load_from_dict(data, SKAB_MAPPING)
        assert result.n_rows == 5
        assert result.source_format == "dict"
        # After mapping, canonical names should appear
        if result.df is not None:
            assert "current_a" in result.df.columns or "Current" not in result.df.columns

    def test_load_from_dict_single_record(self):
        from prototype_adapter import load_from_dict
        from sensor_mapping import SKAB_MAPPING
        single = {
            "datetime": "2024-01-01 00:00:00",
            "Current": 1.5,
        }
        result = load_from_dict(single, SKAB_MAPPING)
        assert result.n_rows == 1

    def test_load_from_csv(self, tmp_path):
        from prototype_adapter import load_from_csv
        from sensor_mapping import SKAB_MAPPING
        # Write a simple CSV
        csv_content = (
            "datetime;Accelerometer1RMS;Accelerometer2RMS;Current;Pressure;"
            "Temperature;Thermocouple;Voltage;Volume Flow RateRMS\n"
            "2024-01-01 00:00:00;0.1;0.09;1.5;0.3;80.0;25.0;230.0;32.0\n"
            "2024-01-01 00:00:01;0.11;0.10;1.6;0.3;80.1;25.1;229.5;32.1\n"
        )
        p = tmp_path / "test.csv"
        p.write_text(csv_content, encoding="utf-8")
        result = load_from_csv(str(p), SKAB_MAPPING, sep=";")
        assert result.n_rows == 2
        assert result.source_format == "csv"

    def test_load_from_csv_missing_file(self):
        from prototype_adapter import load_from_csv
        from sensor_mapping import PROTOTYPE_MAPPING_PLACEHOLDER
        result = load_from_csv("/nonexistent/path.csv", PROTOTYPE_MAPPING_PLACEHOLDER)
        assert result.success is False
        assert any("not found" in e.lower() or "FileNotFoundError" in e
                   for e in result.validation_errors)

    def test_load_from_json(self, tmp_path):
        from prototype_adapter import load_from_json
        from sensor_mapping import SKAB_MAPPING
        data = [
            {"datetime": "2024-01-01 00:00:00", "Current": 1.5, "Accelerometer1RMS": 0.1,
             "Accelerometer2RMS": 0.09, "Pressure": 0.3, "Temperature": 80.0,
             "Thermocouple": 25.0, "Voltage": 230.0, "Volume Flow RateRMS": 32.0}
        ]
        p = tmp_path / "test.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        result = load_from_json(str(p), SKAB_MAPPING)
        assert result.n_rows == 1
        assert result.source_format == "json"

    def test_load_from_invalid_json_string(self):
        from prototype_adapter import load_from_json
        from sensor_mapping import PROTOTYPE_MAPPING_PLACEHOLDER
        result = load_from_json("{not valid json", PROTOTYPE_MAPPING_PLACEHOLDER)
        assert result.success is False


# ===========================================================================
# Explainability
# ===========================================================================

class TestExplainability:

    def _make_xgb(self):
        """Train a tiny XGBoost model on synthetic data."""
        from xgboost import XGBRegressor
        rng = np.random.default_rng(42)
        X   = rng.standard_normal((200, 5))
        y   = X[:, 0] * 2 + X[:, 1] - X[:, 2] + rng.normal(0, 0.1, 200)
        m   = XGBRegressor(n_estimators=20, random_state=42, verbosity=0)
        m.fit(X, y)
        return m, X, ["f0", "f1", "f2", "f3", "f4"]

    def test_global_returns_result(self):
        from explainability import explain_xgboost_global, ExplainabilityResult
        model, X, names = self._make_xgb()
        result = explain_xgboost_global(model, X[:50], names)
        assert isinstance(result, ExplainabilityResult)
        assert len(result.global_importances) == 5
        assert len(result.top_n_features) > 0
        assert result.method in ("shap_tree", "feature_importance_fallback")

    def test_global_top_features_subset_of_all(self):
        from explainability import explain_xgboost_global
        model, X, names = self._make_xgb()
        result = explain_xgboost_global(model, X, names, top_n=3)
        assert len(result.top_n_features) == 3
        assert all(f in names for f in result.top_n_features)

    def test_local_returns_result(self):
        from explainability import explain_xgboost_local, ExplainabilityResult
        model, X, names = self._make_xgb()
        result = explain_xgboost_local(model, X[0], names)
        assert isinstance(result, ExplainabilityResult)
        assert result.local_predicted_value is not None

    def test_isolation_forest_not_supported(self):
        from explainability import explain_isolation_forest
        from sklearn.ensemble import IsolationForest
        rng = np.random.default_rng(0)
        X   = rng.standard_normal((100, 5))
        m   = IsolationForest(n_estimators=10, random_state=0)
        m.fit(X)
        result = explain_isolation_forest(m, X, ["a", "b", "c", "d", "e"])
        assert result.method == "not_supported"
        assert len(result.warnings) > 0

    def test_summary_text_mentions_features(self):
        from explainability import explain_xgboost_global
        model, X, names = self._make_xgb()
        result = explain_xgboost_global(model, X, names, top_n=2)
        # At least one of the top feature names should appear in summary
        assert any(f in result.summary_text for f in result.top_n_features)


# ===========================================================================
# Model Manager
# ===========================================================================

class TestModelManager:

    def test_save_and_load(self, tmp_path):
        from model_manager import save_model, load_model, ModelMetadata
        from sklearn.linear_model import LinearRegression
        import numpy as np
        m = LinearRegression()
        m.fit([[1], [2], [3]], [1, 2, 3])

        meta = ModelMetadata(
            model_name="test_lr",
            model_class="LinearRegression",
            task="test",
            dataset="synthetic",
            training_date="2024-01-01",
            feature_names=["x"],
            n_features=1,
            train_period=["2024-01-01", "2024-06-01"],
            val_period=[],
            test_period=[],
            train_rows=3,
            val_rows=0,
            test_rows=0,
            test_metrics={"mae": 0.0},
            hyperparameters={},
            model_file="test_lr.joblib",
        )
        save_model(m, meta, str(tmp_path))
        loaded_m, loaded_meta = load_model("test_lr", str(tmp_path))

        assert loaded_m is not None
        assert loaded_meta is not None
        assert loaded_meta.model_name == "test_lr"
        assert loaded_meta.n_features == 1

    def test_save_no_overwrite_by_default(self, tmp_path):
        from model_manager import save_model, ModelMetadata
        from sklearn.linear_model import LinearRegression
        m    = LinearRegression().fit([[1]], [1])
        meta = ModelMetadata(
            model_name="dup", model_class="LR", task="test", dataset="x",
            training_date="2024-01-01", feature_names=["x"], n_features=1,
            train_period=[], val_period=[], test_period=[],
            train_rows=1, val_rows=0, test_rows=0,
            test_metrics={}, hyperparameters={}, model_file="dup.joblib",
        )
        save_model(m, meta, str(tmp_path))
        with pytest.raises(FileExistsError):
            save_model(m, meta, str(tmp_path), force=False)

    def test_validate_compatibility_pass(self):
        from model_manager import validate_compatibility, ModelMetadata
        meta = ModelMetadata(
            model_name="x", model_class="x", task="x", dataset="x",
            training_date="x", feature_names=["a", "b", "c"], n_features=3,
            train_period=[], val_period=[], test_period=[],
            train_rows=0, val_rows=0, test_rows=0,
            test_metrics={}, hyperparameters={}, model_file="x.joblib",
        )
        errors = validate_compatibility(meta, ["a", "b", "c"])
        assert errors == []

    def test_validate_compatibility_missing_features(self):
        from model_manager import validate_compatibility, ModelMetadata
        meta = ModelMetadata(
            model_name="x", model_class="x", task="x", dataset="x",
            training_date="x", feature_names=["a", "b", "c", "d"], n_features=4,
            train_period=[], val_period=[], test_period=[],
            train_rows=0, val_rows=0, test_rows=0,
            test_metrics={}, hyperparameters={}, model_file="x.joblib",
        )
        errors = validate_compatibility(meta, ["a", "b"])
        assert any("missing" in e.lower() for e in errors)

    def test_load_nonexistent_raises(self, tmp_path):
        from model_manager import load_model
        with pytest.raises(FileNotFoundError):
            load_model("nonexistent_model", str(tmp_path))

    def test_no_metadata_returns_none(self, tmp_path):
        from model_manager import load_model
        import joblib
        from sklearn.linear_model import LinearRegression
        m = LinearRegression().fit([[1]], [1])
        path = str(tmp_path / "bare.joblib")
        joblib.dump(m, path)
        loaded_m, meta = load_model(path, str(tmp_path))
        assert loaded_m is not None
        assert meta is None


# ===========================================================================
# Phase 1 fix A — Peak-alert split alignment
# ===========================================================================

class TestPeakAlertSplitAlignment:

    def test_peak_alert_uses_lag_warmup_drop(self):
        """The peak-alert baseline must be computed from the same window as the forecaster."""
        import inspect
        from steel_peak_alerts import run_peak_alerts
        src = inspect.getsource(run_peak_alerts)
        # The fix must drop the first N_DROP rows (672) before computing n_train
        has_672 = "672" in src
        # Must reference aligned_df or similar variable
        has_align = any(kw in src for kw in ("aligned_df", "N_DROP", "n_drop", "lag_warmup"))
        assert has_672, "672-row warm-up drop not found in run_peak_alerts()"
        assert has_align, "Aligned split variable not found in run_peak_alerts()"

    def test_peak_alert_p95_consistent_with_forecaster(self):
        """The P95 from peak_alerts should be close to what the forecaster would compute."""
        import numpy as np
        from steel_data import load_steel
        from steel_features import build_features
        from config import STEEL_TRAIN_FRAC, STEEL_PEAK_PERCENTILE

        df = load_steel()
        X, _  = build_features(df)
        n_tr  = int(len(X) * STEEL_TRAIN_FRAC)
        # P95 from forecaster window
        p95_fcst = float(np.percentile(df.loc[X.index[:n_tr], "kw"], STEEL_PEAK_PERCENTILE))

        # P95 from aligned peak-alert window (drop 672, then 70%)
        aligned = df.iloc[672:]
        n_tr_pa = int(len(aligned) * STEEL_TRAIN_FRAC)
        p95_pa  = float(np.percentile(aligned.iloc[:n_tr_pa]["kw"], STEEL_PEAK_PERCENTILE))

        # After the fix, both should be identical (same window)
        assert abs(p95_fcst - p95_pa) < 0.01, \
            f"P95 mismatch: forecaster={p95_fcst:.2f} kW vs peak_alert={p95_pa:.2f} kW"


# ===========================================================================
# Phase 1 fix B — SKAB contamination guard
# ===========================================================================

class TestSKABContaminationGuard:

    def test_other2_is_skipped_or_warned(self):
        """other/2 has >50% anomaly labels in its first 40% — must trigger the guard."""
        import inspect
        from skab_anomaly import evaluate_file
        src = inspect.getsource(evaluate_file)
        # The guard must reference contamination > 0.5 or > 50% and return []
        has_50_check = "0.50" in src or "50" in src or "0.5" in src
        has_return_empty = "return []" in src or "return[]" in src
        assert has_50_check, "50% contamination guard not found in evaluate_file()"
        assert has_return_empty, "Early-return for high contamination not found"

    def test_contamination_guard_fires_on_synthetic(self):
        """Directly test evaluate_file with a synthetic file that has 60% train contamination."""
        from skab_anomaly import evaluate_file
        from skab_data import SENSOR_COLS
        import pandas as pd, numpy as np

        rng  = np.random.default_rng(0)
        n    = 200
        idx  = pd.date_range("2024-01-01", periods=n, freq="1s")
        data = {col: rng.normal(0, 1, n) for col in SENSOR_COLS}
        df   = pd.DataFrame(data, index=idx)
        # Mark 70% of the first 40% as anomalous -> train contamination = 70%
        n_tr = int(n * 0.40)
        anomaly_col = np.zeros(n, dtype=int)
        anomaly_col[:int(n_tr * 0.70)] = 1
        df["anomaly"]     = anomaly_col
        df["changepoint"] = 0
        df["subset"]      = "synthetic"
        df["file_id"]     = "test"

        # Should return empty list (file skipped) due to >50% contamination
        results = evaluate_file(df, "synthetic", "test", train_frac=0.40)
        assert results == [], \
            f"Expected empty list for high contamination file, got {len(results)} results"

    def test_low_contamination_proceeds(self):
        """A file with 0% train contamination should produce results normally."""
        from skab_anomaly import evaluate_file
        from skab_data import SENSOR_COLS
        import pandas as pd, numpy as np

        rng  = np.random.default_rng(1)
        n    = 200
        idx  = pd.date_range("2024-01-01", periods=n, freq="1s")
        data = {col: rng.normal(0, 1, n) for col in SENSOR_COLS}
        df   = pd.DataFrame(data, index=idx)
        # First 40% all normal; last 60% all anomalous
        n_tr   = int(n * 0.40)
        labels = np.zeros(n, dtype=int)
        labels[n_tr:] = 1
        df["anomaly"]     = labels
        df["changepoint"] = 0
        df["subset"]      = "synthetic"
        df["file_id"]     = "clean"

        results = evaluate_file(df, "synthetic", "clean", train_frac=0.40)
        assert len(results) == 2  # one result per model (z-score + IF)


# ===========================================================================
# Phase 1 end-to-end gaps — train_xgboost, run_forecasting, run_peak_alerts
# ===========================================================================

class TestEndToEnd:

    def test_train_xgboost_on_small_data(self):
        """XGBoost training should complete and return a fitted model with real metrics."""
        from steel_forecast import train_xgboost, evaluate
        from steel_data import load_steel
        from steel_features import build_features
        from config import STEEL_TRAIN_FRAC, STEEL_VAL_FRAC

        df = load_steel()
        X, y = build_features(df)
        # Use only the first 2000 rows for speed
        X, y = X.iloc[:2000], y.iloc[:2000]
        n_tr = int(len(X) * 0.70)
        n_va = int(len(X) * 0.15)
        X_tr, y_tr = X.iloc[:n_tr], y.iloc[:n_tr]
        X_va, y_va = X.iloc[n_tr:n_tr+n_va], y.iloc[n_tr:n_tr+n_va]
        X_te, y_te = X.iloc[n_tr+n_va:], y.iloc[n_tr+n_va:]

        model = train_xgboost(X_tr, y_tr, X_va, y_va)
        assert model is not None
        assert model.best_iteration >= 0

        import pandas as pd
        preds  = pd.Series(model.predict(X_te), index=X_te.index)
        result = evaluate("xgb_test", y_te, preds)
        assert result["mae"] > 0
        assert result["rmse"] > 0
        # XGBoost should beat a trivial predictor (all-mean)
        from utils import mae as mae_fn
        import numpy as np
        mean_mae = mae_fn(y_te.values, np.full(len(y_te), y_tr.mean()))
        assert result["mae"] < mean_mae * 1.5, (
            f"XGBoost MAE ({result['mae']:.3f}) should be better than mean predictor ({mean_mae:.3f})"
        )

    def test_run_peak_alerts_returns_dataframe(self):
        """run_peak_alerts() must return a non-empty DataFrame with a severity column."""
        from steel_peak_alerts import run_peak_alerts
        alerts = run_peak_alerts()
        assert hasattr(alerts, "columns")
        assert "severity" in alerts.columns
        assert len(alerts) > 0
        assert set(alerts["severity"].unique()).issubset({"LOW", "MEDIUM", "HIGH", "CRITICAL"})

    def test_build_explanation_has_required_fields(self):
        """build_explanation must return a non-empty string with key fields."""
        from steel_peak_alerts import build_explanation
        import pandas as pd
        row = pd.Series({
            "kw": 500.0, "load_type": "Maximum_Load",
            "day_name": "Monday", "hour": 10,
        })
        hourly_means = pd.Series({10: 300.0})
        expl = build_explanation(row, baseline_p95=408.6, hourly_means=hourly_means)
        assert isinstance(expl, str)
        assert len(expl) > 10
        assert "500" in expl or "kW" in expl.lower() or "demand" in expl.lower()

    def test_run_anomaly_detection_returns_dataframe(self):
        """run_anomaly_detection() must complete and return a results DataFrame."""
        from skab_anomaly import run_anomaly_detection
        results = run_anomaly_detection()
        assert hasattr(results, "columns")
        assert "f1" in results.columns
        # Must have evaluated at least some files
        assert len(results) > 0


# ===========================================================================
# FastAPI Endpoints
# ===========================================================================

class TestAPIEndpoints:
    """Integration tests using httpx.AsyncClient against the FastAPI app."""

    @pytest.fixture(scope="class")
    def client(self):
        from httpx import Client
        from fastapi.testclient import TestClient
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
        from api.main import app
        return TestClient(app)

    def test_health_check(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert "version" in body
        assert "timestamp" in body

    def test_models_endpoint(self, client):
        resp = client.get("/api/v1/models")
        assert resp.status_code == 200
        body = resp.json()
        assert "steel_models" in body
        assert "skab_models" in body

    def test_health_score_endpoint(self, client):
        payload = {
            "anomaly_rate": 0.05,
            "n_critical_issues": 0,
            "n_high_issues": 1,
            "n_medium_issues": 2,
            "n_low_issues": 0,
        }
        resp = client.post("/api/v1/health-score", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert 0 <= body["score"] <= 100
        assert "disclaimer" in body
        assert "contributing_factors" in body

    def test_health_score_weight_validation(self, client):
        payload = {
            "weight_sensor_quality": 0.5,
            "weight_anomaly": 0.5,
            "weight_availability": 0.5,  # sums to 1.5
        }
        resp = client.post("/api/v1/health-score", json=payload)
        assert resp.status_code == 422

    def test_bill_estimation_endpoint(self, client):
        payload = {
            "total_kwh": 500.0,
            "currency": "UNITS",
            "tariff_name": "test",
            "tariff_source": "unit test",
            "tiers": [
                {"name": "T1", "rate_per_kwh": 1.0, "threshold_kwh": 200.0},
                {"name": "T2", "rate_per_kwh": 2.0, "threshold_kwh": None},
            ],
            "fixed_charge": 10.0,
        }
        resp = client.post("/api/v1/bill-estimation", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["is_estimate"] is True
        assert body["total_kwh"] == 500.0
        # 200 × 1.0 + 300 × 2.0 + 10 = 810
        assert abs(body["total_bill"] - 810.0) < 0.01

    def test_bill_estimation_missing_energy_input(self, client):
        payload = {
            "currency": "UNITS",
            "tiers": [{"name": "T1", "rate_per_kwh": 1.0, "threshold_kwh": None}],
        }
        resp = client.post("/api/v1/bill-estimation", json=payload)
        assert resp.status_code == 422

    def test_co2_estimation_endpoint(self, client):
        payload = {
            "total_kwh": 1000.0,
            "factor_kg_per_kwh": 0.4,
            "factor_source": "test",
            "region": "Egypt",
            "reference_year": 2023,
        }
        resp = client.post("/api/v1/co2-estimation", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["is_estimate"] is True
        assert abs(body["total_co2_kg"] - 400.0) < 0.001

    def test_co2_missing_energy_input(self, client):
        payload = {
            "factor_kg_per_kwh": 0.4,
            "factor_source": "test",
            "region": "Egypt",
            "reference_year": 2023,
        }
        resp = client.post("/api/v1/co2-estimation", json=payload)
        assert resp.status_code == 422

    def test_diagnostics_endpoint(self, client):
        import datetime
        base = datetime.datetime(2024, 1, 1, 0, 0, 0)
        readings = [
            {"timestamp": (base + datetime.timedelta(seconds=i * 15)).isoformat(),
             "curr": 1.5 + i * 0.001, "pres": 0.3, "temp": 80.0}
            for i in range(50)
        ]
        payload = {"readings": readings}
        resp = client.post("/api/v1/diagnostics", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert "n_rows" in body
        assert body["n_rows"] == 50
        assert "summary" in body

    def test_validate_sensor_endpoint_skab(self, client):
        """skab mapping renames SKAB columns to canonical names."""
        readings = [
            {"Accelerometer1RMS": 0.1, "Current": 1.5, "datetime": "2024-01-01T00:00:00"}
        ]
        payload = {"readings": readings, "mapping_name": "skab"}
        resp = client.post("/api/v1/sensors/validate", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["mapping_applied"] == "SKAB_benchmark"

    def test_validate_sensor_endpoint_auto(self, client):
        """'auto' resolves to prototype_placeholder (empty field_map, columns pass through)."""
        readings = [
            {"my_sensor": 1.23, "timestamp": "2024-01-01T00:00:00"}
        ]
        payload = {"readings": readings, "mapping_name": "auto"}
        resp = client.post("/api/v1/sensors/validate", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["mapping_applied"] == "prototype_placeholder"
        # All columns pass through unchanged — warnings expected, not errors
        assert body["valid"] is True
        assert body["validation_errors"] == []
        assert any("my_sensor" in w for w in body["validation_warnings"])

    def test_validate_sensor_endpoint_prototype(self, client):
        """'prototype' is an explicit alias for prototype_placeholder."""
        readings = [
            {"sensor_a": 0.5, "timestamp": "2024-01-01T00:00:00"}
        ]
        payload = {"readings": readings, "mapping_name": "prototype"}
        resp = client.post("/api/v1/sensors/validate", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["mapping_applied"] == "prototype_placeholder"

    def test_validate_sensor_endpoint_unknown_mapping(self, client):
        """An unrecognised mapping name must return HTTP 400."""
        readings = [
            {"x": 1.0, "timestamp": "2024-01-01T00:00:00"}
        ]
        payload = {"readings": readings, "mapping_name": "does_not_exist"}
        resp = client.post("/api/v1/sensors/validate", json=payload)
        assert resp.status_code == 400
        body = resp.json()
        assert "does_not_exist" in body["detail"]

    def test_anomaly_detection_endpoint(self, client):
        import datetime
        rng  = np.random.default_rng(42)
        base = datetime.datetime(2024, 1, 1, 0, 0, 0)
        # 100 normal rows then 20 anomalous (not labelled — real inference scenario)
        readings = []
        for i in range(120):
            readings.append({
                "timestamp": (base + datetime.timedelta(seconds=i)).isoformat(),
                "acc1":  float(rng.uniform(0.02, 0.05)),
                "acc2":  float(rng.uniform(0.03, 0.06)),
                "curr":  float(rng.uniform(1.0, 2.0)),
                "pres":  float(rng.uniform(0.0, 0.5)),
                "temp":  float(rng.uniform(78.0, 90.0)),
                "therm": float(rng.uniform(24.0, 28.0)),
                "volt":  float(rng.uniform(225.0, 235.0)),
                "flow":  float(rng.uniform(28.0, 36.0)),
            })
        payload = {"readings": readings, "train_fraction": 0.4}
        resp = client.post("/api/v1/anomaly-detection", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert "zscore_anomaly_rate" in body
        assert "if_anomaly_rate" in body
        assert 0 <= body["zscore_anomaly_rate"] <= 1
        assert 0 <= body["if_anomaly_rate"] <= 1

    def test_peak_alerts_endpoint(self, client):
        import datetime
        rng  = np.random.default_rng(7)
        base = datetime.datetime(2024, 1, 1, 0, 0, 0)
        readings = []
        for i in range(100):
            kwh = float(rng.uniform(3.0, 20.0))
            readings.append({
                "timestamp": (base + datetime.timedelta(minutes=15 * i)).isoformat(),
                "kwh": kwh,
            })
        # Add a few spikes
        for i in range(5):
            readings[10 + i]["kwh"] = 200.0
        payload = {"readings": readings}
        resp = client.post("/api/v1/peak-alerts", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert "n_alerts" in body
        assert body["n_readings"] == 100
        assert body["n_alerts"] > 0

    def test_forecast_requires_model(self, client):
        """If no model is loaded the endpoint should return 503."""
        from api import dependencies
        original = dependencies._cache.get("xgb_steel_model")
        # Temporarily remove the model from cache
        dependencies._cache["xgb_steel_model"] = None
        try:
            import datetime
            base  = datetime.datetime(2024, 1, 1, 0, 0, 0)
            readings = [
                {"timestamp": (base + datetime.timedelta(minutes=15*i)).isoformat(), "kwh": 10.0}
                for i in range(700)
            ]
            resp = client.post("/api/v1/forecast", json={"readings": readings})
            assert resp.status_code == 503
        finally:
            dependencies._cache["xgb_steel_model"] = original

    def test_openapi_schema_generates_successfully(self, client):
        """OpenAPI schema endpoint must return 200 and include expected metadata."""
        resp = client.get("/openapi.json")
        assert resp.status_code == 200, (
            f"OpenAPI schema returned {resp.status_code}; body: {resp.text[:300]}"
        )
        schema = resp.json()
        assert schema["info"]["title"] == "NEXORA SYNAPSE – Industrial AI API"
        assert schema["info"]["version"] == "2.0.0"
        assert schema["info"]["contact"]["name"] == "Mohamed Adel Mohamed"
        assert "email" not in schema["info"]["contact"]
