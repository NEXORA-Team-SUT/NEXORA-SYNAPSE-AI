# AI-Powered Data for Monitoring, Analyzing, and Managing

**Team Name:** NEXORA  
**Academic Year:** 2026/2027  
**Supervisor:** Dr. Mohamed A. Saleh  
**AI & Data Science:** Mohamed Adel Mohamed

---

## 1. Project Overview

**AI-Powered Data for Monitoring, Analyzing, and Managing** is an AI-enabled industrial energy management and monitoring project designed to help industrial facilities understand their energy consumption, predict future demand, identify abnormal behavior, and support better operational decisions.

The system uses data analysis, machine learning, and AI-based services to transform industrial data into useful insights.

The current implementation is a **Proof of Concept (PoC)** based on publicly available industrial datasets. The initial focus is on a single-machine monitoring scenario.

### Main Objectives

- Monitor industrial energy consumption.
- Analyze historical energy usage and consumption patterns.
- Forecast future energy demand.
- Identify unusual behavior and potential anomalies.
- Detect potential peak-load conditions.
- Estimate electricity costs and carbon emissions.
- Provide machine and sensor health indicators.
- Expose AI capabilities through a REST API.

## 2. System Workflow

The system follows four main stages:

| Stage | Description |
|---|---|
| MONITOR | Collect and process industrial energy and sensor data. |
| ANALYZE | Examine consumption patterns and identify unusual behavior. |
| PREDICT | Forecast energy consumption and estimate future demand. |
| MANAGE | Generate alerts, indicators, and insights to support decisions. |

## 3. Project Architecture

The project is organized into separate layers:

1. **Data Layer:** Stores and provides access to the industrial datasets.
2. **Data Processing Layer:** Handles cleaning, preprocessing, feature engineering, and transformations.
3. **AI/ML Layer:** Contains trained machine learning models and analytical algorithms.
4. **AI Services Layer:** Provides forecasting, anomaly detection, peak alerts, and other analytical services.
5. **API Layer:** Exposes the services through FastAPI endpoints.
6. **Testing and Evaluation Layer:** Contains tests, evaluation results, reports, and model metadata.

## 4. Datasets

The current Proof of Concept uses two publicly available datasets.

### 4.1 Steel Industry Energy Consumption Dataset

**File:** `Steel_industry_data.csv`

This dataset contains industrial energy consumption readings recorded at 15-minute intervals.

It includes information such as:

- Timestamp.
- Usage of different energy-related measurements.
- Load type.
- Weekday and day-related information.
- Other numerical and categorical features.

**Dataset size:** 35,040 readings and 11 columns.

**Main Applications:**

- Exploratory Data Analysis (EDA).
- Energy consumption analysis.
- Feature engineering.
- Energy forecasting.
- Peak-load analysis and alerts.
- Electricity-bill estimation.
- Carbon emissions estimation.

### 4.2 SKAB – Skoltech Anomaly Benchmark

SKAB is used for industrial anomaly detection research and evaluation.

It provides time-series sensor measurements and anomaly labels.

**Main Applications:**

- Sensor data exploration.
- Data preprocessing.
- Anomaly detection.
- Isolation Forest model development.
- Model evaluation.
- Comparison of anomaly detection results.

## 5. Phase 1 – Data Analysis and AI Model Development

Phase 1 focused on preparing the datasets, understanding industrial data, developing AI models, and evaluating their results.

### 5.1 Steel Dataset Analysis

The Steel dataset was explored and processed to understand energy consumption behavior.

Implemented work includes:

- Data loading and inspection.
- Data quality checks.
- Exploratory Data Analysis.
- Statistical analysis.
- Feature engineering.
- Energy consumption visualization.
- Peak-load analysis.
- Forecasting preparation and model development.

### 5.2 Energy Forecasting

A machine learning model was developed to predict energy consumption using historical industrial data.

**Model:** XGBoost.

**Model artifact:**

`models/steel/xgboost_steel_energy.joblib`

The model is accompanied by metadata describing its saved configuration and related information.

### 5.3 Peak-Load Analysis

Peak-load analysis examines energy consumption patterns to identify periods of unusually high demand.

The implementation generates peak-related outputs that can support operational monitoring and alert generation.

### 5.4 SKAB Anomaly Detection

The SKAB dataset was used to develop and evaluate anomaly detection models.

**Main algorithm:** Isolation Forest.

The implementation includes:

- Dataset preprocessing.
- Model training.
- Scaler preparation where applicable.
- Anomaly prediction.
- Evaluation and result generation.
- Saved model artifacts and metadata.

Model artifacts are stored under:

`models/skab/`

## 6. Phase 2 – AI Services and API Integration

Phase 2 focused on making the developed AI functionality accessible through organized Python services and a FastAPI application.

### 6.1 Implemented AI Service Areas

The project includes service modules covering the following capabilities:

| Service | Purpose |
|---|---|
| Energy Forecasting | Predict future energy consumption. |
| Peak Alerts | Identify potential high-demand periods. |
| Anomaly Detection | Detect unusual patterns in industrial data. |
| Bill Estimation | Estimate electricity costs from energy consumption. |
| CO₂ Estimation | Estimate carbon emissions. |
| Health Score | Provide an indicator of machine or system health. |
| Sensor Validation | Validate incoming sensor measurements. |
| Sensor Diagnostics | Analyze sensor-related issues. |
| Model Management | Manage and access available trained models. |

### 6.2 FastAPI Integration

FastAPI is used to expose the AI services through REST API endpoints.

The API is organized into routers to separate functionality and make the application easier to maintain.

The current router modules include:

- `anomaly.py`
- `energy.py`
- `forecasting.py`
- `health.py`
- `machine.py`
- `models_info.py`
- `sensors.py`

Additional API components include:

- `main.py` – Application entry point.
- `dependencies.py` – Shared dependencies.
- `schemas.py` – Request and response data schemas.

**Note:** Refer to the actual router definitions and FastAPI Swagger documentation for the exact endpoint paths, HTTP methods, request parameters, and response structures.

## 7. Project Structure

The main repository is organized as follows:

```text
NEXORA-SYNAPSE-AI/
│
├── data/
│   └── raw/
│       ├── energy_steel/
│       │   └── Steel_industry_data.csv
│       │
│       └── skab/
│
├── docs/
│   ├── DATASETS_README.md
│   ├── MODEL_EVALUATION.md
│   ├── PHASE1_VERIFICATION.md
│   ├── PROJECT_AUDIT.md
│   └── WORKLOG.md
│
├── models/
│   ├── steel/
│   │   ├── xgboost_steel_energy.joblib
│   │   └── model metadata
│   │
│   └── skab/
│       ├── Isolation Forest models
│       ├── scaler artifacts
│       └── model metadata
│
├── reports/
│   ├── figures/
│   │   ├── steel/
│   │   └── skab/
│   │
│   ├── steel/
│   └── skab/
│
├── src/
│   ├── api/
│   │   ├── routers/
│   │   ├── main.py
│   │   ├── dependencies.py
│   │   └── schemas.py
│   │
│   ├── AI and data processing modules
│   └── run_phase1.py
│
├── tests/
│   ├── test_phase1.py
│   └── test_phase2.py
│
├── requirements.txt
└── README.md
```

*This is a simplified overview. Some directories contain additional files and subdirectories.*

## 8. Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Main programming language. |
| Pandas | Data manipulation and analysis. |
| NumPy | Numerical operations. |
| Matplotlib | Data visualization. |
| Seaborn | Statistical visualization. |
| Scikit-learn | Machine learning and preprocessing. |
| XGBoost | Energy forecasting model. |
| Isolation Forest | Anomaly detection. |
| Joblib | Saving and loading model artifacts. |
| FastAPI | REST API development. |
| Uvicorn | ASGI application server. |
| Pytest | Automated testing. |
| Git & GitHub | Version control and collaboration. |

## 9. Installation and Setup

### 9.1 Clone the Repository

```bash
git clone https://github.com/moadel20/NEXORA-SYNAPSE-AI.git
```

Navigate to the project directory:

```bash
cd NEXORA-SYNAPSE-AI
```

### 9.2 Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 9.3 Install Dependencies

```bash
pip install -r requirements.txt
```

## 10. Running the Application

### 10.1 Start the FastAPI Server

From the project root directory:

```bash
uvicorn src.api.main:app --reload
```

### 10.2 Access API Documentation

After starting the server, open:

- **Swagger UI:** http://127.0.0.1:8000/docs
- **ReDoc:** http://127.0.0.1:8000/redoc

Swagger UI provides an interactive interface for exploring and testing the API endpoints.

### 10.3 Run Phase 1

The Phase 1 execution script is:

```bash
python src/run_phase1.py
```

Run this only when the required datasets and dependencies are available.

## 11. Testing

The project includes automated tests for the implemented phases.

Run the test suite from the project root:

```bash
pytest -v
```

The test files include:

- `tests/test_phase1.py`
- `tests/test_phase2.py`

Testing results should be verified in the local environment before reporting the project as fully tested.

## 12. Model Artifacts and Reports

The project stores trained models, supporting artifacts, and analytical outputs separately.

### Model Artifacts

The `models/` directory contains saved machine learning models and related files.

Common artifact formats include:

- `.joblib` – Saved model or preprocessing objects.
- `_scaler.joblib` – Saved scaling objects.
- `_metadata.json` – Model metadata.

### Reports

The `reports/` directory contains generated analytical outputs, including:

- CSV evaluation results.
- Aggregated anomaly detection results.
- Energy and peak-load analysis outputs.
- Generated figures and visualizations.

These files support model evaluation, analysis, and project documentation.

## 13. Current Project Status

The current implementation represents a software-based Proof of Concept.

| Component | Status |
|---|---|
| Steel dataset analysis | Implemented |
| SKAB dataset analysis | Implemented |
| Energy forecasting model | Developed |
| Peak-load analysis | Implemented |
| Isolation Forest anomaly detection | Developed |
| Model artifact management | Implemented |
| AI service modules | Implemented |
| FastAPI integration | Implemented |
| Automated test suite | Available |
| Physical hardware integration | Future work |
| Real-machine validation | Future work |
| Live industrial sensor integration | Future work |
| Frontend/dashboard integration | Future work |

*Implementation status does not automatically imply successful validation under real industrial operating conditions.*

## 14. Future Work

Potential future development includes:

1. Integrating physical sensors and industrial hardware.
2. Connecting the system to live industrial data streams.
3. Validating the AI models using real-machine measurements.
4. Improving model accuracy and reliability with additional data.
5. Developing a monitoring dashboard.
6. Adding real-time alert delivery.
7. Expanding the system to support multiple machines.
8. Deploying the application in an industrial environment.

## 15. Team

**NEXORA**

Project: **AI-Powered Data for Monitoring, Analyzing, and Managing**

Academic Year: **2026/2027**

Supervisor: **Dr. Mohamed A. Saleh**


---

## 16. Repository

GitHub Repository:

https://github.com/moadel20/NEXORA-SYNAPSE-AI

---

**NEXORA – Turning Industrial Data into Intelligent Decisions.**
