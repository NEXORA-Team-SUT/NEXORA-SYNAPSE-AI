# NEXORA | SYNAPSE – AI Part

AI-enabled Industrial Energy Management and Anomaly Monitoring System  
**Project I – Academic Year 2026/2027**

- **Supervisor:** Dr. Mohamed A. Saleh
- **AI & Data Science:** Mohamed Adel Mohamed
- **Team:** NEXORA

## Project Overview

SYNAPSE is an AI-enabled system designed to monitor industrial energy consumption, forecast future energy demand, detect abnormal operating behavior, and support energy-efficiency decisions.

The current implementation focuses on a proof of concept using publicly available industrial datasets. Hardware integration and real-machine validation have not been completed yet.

## AI Pipeline

**MONITOR → PREDICT → DETECT → RECOMMEND**

- **Monitor:** Analyze industrial energy consumption data.
- **Predict:** Forecast future energy demand.
- **Detect:** Identify unusual energy consumption and anomalous machine behavior.
- **Recommend:** Provide insights that can support energy-management decisions.

## Current Implementation – Phase 1

The AI implementation currently includes:

### 1. Steel Industry Energy Analysis
- Data loading and preprocessing.
- Exploratory Data Analysis (EDA).
- Feature engineering.
- Energy forecasting.
- Peak-load alert analysis.

### 2. SKAB Anomaly Detection
- SKAB dataset loading and preprocessing.
- Exploratory data analysis.
- Anomaly detection experiments.
- Model evaluation.

### 3. Supporting Components
- Shared configuration and utility modules.
- Model evaluation documentation.
- Generated reports, tables, and figures.

## Project Structure

```text
NEXORA-SYNAPSE-AI/
│
├── data/
│   └── raw/
│       ├── energy_steel/
│       └── skab/
│
├── docs/
│   ├── WORKLOG.md
│   ├── MODEL_EVALUATION.md
│   ├── PHASE1_VERIFICATION.md
│   └── PROJECT_AUDIT.md
│
├── models/
│   ├── steel/
│   └── skab/
│
├── notebooks/
│   └── practice.py
│
├── reports/
│   ├── steel/
│   ├── skab/
│   └── figures/
│
├── src/
│   ├── run_phase1.py
│   ├── config.py
│   ├── utils.py
│   ├── steel_data.py
│   ├── steel_eda.py
│   ├── steel_features.py
│   ├── steel_forecast.py
│   ├── steel_peak_alerts.py
│   ├── skab_data.py
│   ├── skab_eda.py
│   └── skab_anomaly.py
│
├── tests/
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/moadel20/NEXORA-SYNAPSE-AI.git
cd NEXORA-SYNAPSE-AI
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Execution

The Phase 1 execution entry point is:

```bash
python src/run_phase1.py
```

For individual analysis and implementation modules, refer to the scripts inside `src/`.

## Datasets

The project currently uses:

- **Steel Industry Energy Consumption:** UCI Machine Learning Repository – Dataset 851.
- **SKAB:** Skoltech Anomaly Benchmark for anomaly detection research.

Dataset documentation and licensing information are available in:

`docs/DATASETS_README.md`

## Project Documentation

For implementation details and progress, see:

- `docs/WORKLOG.md` – Development progress and completed tasks.
- `docs/MODEL_EVALUATION.md` – Model evaluation results.
- `docs/PHASE1_VERIFICATION.md` – Phase 1 verification.
- `docs/PROJECT_AUDIT.md` – Project audit and implementation review.

## Current Status

**Phase 1 – AI Implementation**

Core AI components have been implemented and documented using public datasets.

**Not yet completed:**
- Hardware integration.
- Real-machine testing.
- Validation using live industrial sensor readings.
- Full system integration with the web application.

---

**NEXORA Team | SYNAPSE Project | 2026/2027**
