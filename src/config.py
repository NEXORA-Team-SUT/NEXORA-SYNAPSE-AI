"""
config.py  –  Central configuration for all NEXORA SYNAPSE Phase-1 scripts.

Change the DATA_ROOT path if datasets are stored elsewhere.
All other scripts import from here so there is a single place to update paths.
"""

import os

# ---------------------------------------------------------------------------
# Root paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_ROOT = os.path.join(PROJECT_ROOT, "data", "raw")

STEEL_CSV = os.path.join(DATA_ROOT, "energy_steel", "Steel_industry_data.csv")
SKAB_ROOT = os.path.join(DATA_ROOT, "skab")

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
DOCS_DIR = os.path.join(PROJECT_ROOT, "docs")

STEEL_MODELS_DIR = os.path.join(MODELS_DIR, "steel")
SKAB_MODELS_DIR = os.path.join(MODELS_DIR, "skab")
STEEL_REPORTS_DIR = os.path.join(REPORTS_DIR, "steel")
SKAB_REPORTS_DIR = os.path.join(REPORTS_DIR, "skab")
STEEL_FIGS_DIR = os.path.join(REPORTS_DIR, "figures", "steel")
SKAB_FIGS_DIR = os.path.join(REPORTS_DIR, "figures", "skab")

# ---------------------------------------------------------------------------
# Steel dataset parameters
# ---------------------------------------------------------------------------
STEEL_INTERVAL_HOURS = 0.25          # one reading every 15 minutes
STEEL_PEAK_PERCENTILE = 95           # P95 defines the peak-alert threshold
STEEL_PF_LIMIT = 90.0                # low power-factor alert threshold (%)
STEEL_Z_THRESHOLD = 3.0              # z-score threshold for anomaly preview
STEEL_TRAIN_FRAC = 0.70              # 70% train
STEEL_VAL_FRAC   = 0.15              # 15% validation
# remaining 15% → test  (all splits are chronological)
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Peak-load alert severity thresholds (multiples of P95 baseline)
# ---------------------------------------------------------------------------
PEAK_ALERT_LOW     = 1.00            # ≥ P95  → LOW severity
PEAK_ALERT_MEDIUM  = 1.10            # ≥ 110% of P95 → MEDIUM
PEAK_ALERT_HIGH    = 1.25            # ≥ 125% of P95 → HIGH
PEAK_ALERT_CRITICAL = 1.40           # ≥ 140% of P95 → CRITICAL

# ---------------------------------------------------------------------------
# SKAB parameters
# ---------------------------------------------------------------------------
# Fraction of each individual file treated as "normal" training data.
# SKAB files start normal and then contain the anomaly.
SKAB_NORMAL_TRAIN_FRAC = 0.40        # first 40% of each anomaly file = train
# Contamination estimate for Isolation Forest
SKAB_IF_CONTAMINATION = 0.05
MAX_TRAIN_CONTAMINATION_PCT = 0.05   # SKAB: warn if train portion has >5% anomaly labels
SKAB_LAG_WARMUP_ROWS = 672           # rows dropped by longest feature lag (for split alignment)

# ---------------------------------------------------------------------------
# Shared split alignment constant
# ---------------------------------------------------------------------------
# Rows in the steel feature matrix after the lag warm-up drop (672 rows).
# Used by both the forecaster and peak-alerts to keep n_train consistent.
FEATURE_MATRIX_ROWS = 34368          # rows in feature matrix after lag warm-up drop
