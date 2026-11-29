# NEXORA | SYNAPSE - AI Part

AI-enabled industrial energy management and anomaly monitoring (Project I, 2026/2027).
Supervisor: Dr. Mohamed A. Saleh. AI part: Mohamed Adel Mohamed.

Status: proposal / implementation plan. No hardware results yet. See `docs/WORKLOG.md` for progress.

## Pipeline
MONITOR -> PREDICT -> DETECT -> RECOMMEND

## Folders
- `data/raw/energy_steel` - Steel Industry Energy Consumption (UCI 851) -> energy forecasting
- `data/raw/skab` - SKAB water-pump benchmark -> anomaly detection
- `src/` - numbered scripts (run in order)
- `notebooks/` - experiments
- `models/` - saved models
- `reports/` - generated tables and figures
- `docs/` - dataset documentation and work log

## Run
    pip install -r requirements.txt
    python src/01_steel_eda.py

## Datasets and licences
See `docs/DATASETS_README.md`. SKAB is GPL v3 (copy in `data/raw/skab`).
