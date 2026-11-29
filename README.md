# 🚚 Freight Rate Prediction

> A LightGBM model that predicts the posted rate of a freight load, validated out of time so the score reflects how it would work on future loads.

## Overview

Given a load's lane (pickup and delivery coordinates), distance, equipment type, weight and pickup date, the model predicts its posted rate in dollars. It was trained on January to October 2025 loads and checked on the later November to December 2025 set.

## Approach

- **Validation:** `validation.csv` (Nov to Dec 2025) comes strictly after `train_test.csv` (Jan to Oct 2025), so I use expanding-window folds in time: train before July and test July to August, train before September and test September, train before October and test October. Random K-fold would give optimistic numbers.
- **Target and model:** the target is log(rate per mile). The prediction is `exp(prediction) x distance`. The model is LightGBM with L1 loss, which handles the roughly 1.5% heavy label outliers, averaged over 3 seeds.
- **Features** (`src/features.py`): distance and log distance, great-circle distance, cleaned weight and a missing-weight flag, pickup and delivery latitude and longitude, equipment type and day of week.
- **Cleaning:** negative weights (0.6%) are converted to absolute values. Missing weights (0.6%) are set to NaN with a flag. The 70-mile floor on very short lanes is kept as is.
- **Dropped features:** `market_index` adds a 2 to 6% bias out of time (MAE goes from about 100 to about 145), and `quote_signal` has a correlation with rate that flips sign by month.

## Results

Mean over the 3 out-of-time folds (`outputs/cv_results.csv`):

| | MAE | MAPE | MedAPE |
|---|---|---|---|
| LightGBM model | $100 | 4.35% | 1.66% |
| Baseline (median $/mile per equipment type) | $227 | 10.4% | 6.8% |

The full write-up is in `outputs/Freight_Rate_Report.pdf`.

**Limitation:** the December chart inputs carry no market or quote values and the model has no seasonal or date-trend feature, so only day of week varies in that chart (about 1%).

## Project structure

```text
src/features.py    cleaning and feature engineering
src/train.py       time-based cross-validation, final model, predictions
src/score.py       scores predictions and draws the December chart
data/              train_test.csv, validation.csv and templates
outputs/           predictions, cv_results.csv, report PDF, scorer chart
```

## Run

```bash
python -m pip install -r requirements.txt
python src/train.py --data-dir data --out-dir outputs
python src/score.py --predictions outputs/validation_predictions.csv \
                --december-predictions outputs/december_chart_inputs.csv \
                --output-dir outputs/scorer_results
```

Outputs: `outputs/validation_predictions.csv`, the filled `outputs/december_chart_inputs.csv`, `outputs/cv_results.csv` and `outputs/scorer_results/candidate_december.png`.

## Tech stack

Python, pandas, NumPy, LightGBM, Matplotlib

---

Made by Ahmed Ashraf.
