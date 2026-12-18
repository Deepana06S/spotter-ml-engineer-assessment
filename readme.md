# Spotter Machine Learning Engineer Assessment

## Problem statement
Build a freight-rate prediction system that estimates the posted rate for truck-load opportunities using shipment, route, equipment, date, and market features.

## Objectives
- Engineer robust freight and geographic features.
- Train a hybrid model for typical loads and temporal/geographic effects.
- Use chronological holdouts and unseen-city evaluation.
- Generate the required 12,000-row November validation submission.
- Generate 31 December route predictions and a December chart.

## Dataset overview
The development dataset spans 2025-01-01 through 2025-10-31 and contains 48,000 training rows. It includes load identifiers, pickup and delivery cities and coordinates, distance, equipment, weight, date, market index, quote signal, and posted rate. The November validation file contains 12,000 loads but no posted-rate labels.

## Data preprocessing
- Converts dates and numeric fields safely.
- Takes absolute values of sign-flipped weights.
- Imputes missing weights using training equipment medians, with a global fallback.
- Builds a training-city coordinate lookup and imputes missing coordinates.
- Imputes missing market indices with a calendar Ridge model.
- Validates required columns, dates, distances, equipment categories, identifiers, and target values.

## Feature engineering
Features include log, inverse, and square-root distance; weight and weight-per-mile; market index; cyclic day-of-week features; year trend; month progress; quarter progress and quarter-end decay; Haversine distance, bearing, circuity, geographic deltas, and midpoints; and equipment indicators.

## Model methodology
The solution uses a hybrid model:

1. A weighted Huber linear stage models rate per mile with distance curves, geographic terms, equipment interactions, trend, and quarter-end effects.
2. A LightGBM Huber residual stage captures nonlinear route and residual patterns.

The final predicted rate is the combined rate per mile times distance, with a minimum RPM guard and positive-rate validation.

## Validation strategy
Chronological holdouts are used rather than random splits:
- August holdout
- September holdout
- October holdout
- September-through-October horizon
- Unseen-city October holdout

November validation accuracy cannot be calculated because Spotter does not provide ground-truth November labels.

## Development evaluation results
These are development metrics, not November validation accuracy.

| Evaluation | MAE | MedAE | RMSE |
|---|---:|---:|---:|
| August | $80.57 | $20.53 | $613.05 |
| September | $85.07 | $23.51 | $611.10 |
| October | $98.43 | $27.48 | $647.18 |
| September-October | $92.72 | $26.32 | $630.03 |
| Unseen-city October | $99.72 | $27.57 | $722.41 |

## Folder structure
```text
.
|-- src/                 Core preprocessing, features, model, evaluation, prediction
|-- tests/               Automated pipeline tests
|-- scripts/             Diagnostics and development experiments
|-- config/settings.json Pipeline configuration
|-- reports/             Evaluation reports, figures, and assessment report
|-- models/              Trained artifact and metadata
|-- outputs/             Generated December output copy
|-- score.py             Official candidate validation and chart scorer
|-- run_pipeline.py      End-to-end pipeline entry point
|-- validation_predictions.csv
|-- README.md
|-- requirements.txt
```

## Technologies
- Python
- pandas and NumPy
- scikit-learn
- LightGBM
- Matplotlib
- pytest
- Ruff
- ReportLab

## Installation
Create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The repository excludes `.venv/`, private datasets, credentials, and model binaries.

## Execute the pipeline
Evaluation, final training, and prediction:

```powershell
python run_pipeline.py
```

Skip evaluation and retraining and use the existing final artifact:

```powershell
python run_pipeline.py --skip-eval
```

Run the pipeline and official scorer:

```powershell
python run_pipeline.py --skip-eval --run-scorer
```

Direct prediction from the existing model:

```powershell
python src\predict.py
```

## Tests
```powershell
python -m pytest -q
```

## Ruff
```powershell
python -m ruff check . --exclude .venv --exclude data
```

## Scorer
```powershell
python score.py --predictions validation_predictions.csv --december-predictions data\december_chart_inputs.csv --output-dir scorer_results
```

## Output files
- `validation_predictions.csv`: Exactly 12,000 rows with `load_id,predicted_rate`.
- `outputs/december_chart_predictions.csv`: 31 fixed December rates.
- `scorer_results/candidate_december.png`: December chart.
- `reports/Spotter_ML_Assessment_Report.pdf`: Technical assessment report.
- `reports/loom_video_script.md`: 2-3 minute presentation script.

## Limitations
- November ground-truth labels are unavailable.
- Holdout performance can vary across cities, routes, quarters, and outlier rates.
- Missing market-index and coordinate values depend on fitted lookup or calendar imputers.
- The Huber stage may emit convergence warnings on small synthetic test data; the existing verified model outputs are preserved.

## Future improvements
Potential improvements include richer route embeddings, uncertainty estimation, robust outlier modeling, rolling backtests, origin/destination calibration, and automated model monitoring.
