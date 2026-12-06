# InCommodities Case Crunch 2026: Kaggle 2nd Place

**Competition**: Forecast hourly day-ahead electricity spot prices for France and UK over an 8-month out-of-sample period (Jul 2024 – Feb 2025)  
**Metric**: RMSE averaged across FR and UK targets  
**Result**: 2nd / 7 teams, score **20.0781** (benchmark: 21.43, 1st: 19.55)  
**Team**: Mathieu Chabirand, Paul Montier (@PaulMONTIER)

---

## Solution Overview

```
7 FR models:  CatBoost(Quantile:0.6) + LightGBM(MAE) + XGBoost(PseudoHuber)
              + ElasticNet + DNN[192,96] + Ridge(fundamentals) + SR
8 UK models:  same + XGB_cluster (4 temporal clusters, 6h-shifted)

FR target:    spot − STL_trend(spot_la, period=168h)
UK target:    spot − merit_order_cost  (gas/0.50 + emission×0.37)

SR:           Residual Stacking: 39–44 thematic sub-models per market
              → Ridge meta-learner predicts residual error of ensemble v9

Ensemble:     weights per hourly regime (5 regimes: night/morning/day/peak/late)
HBC:          hourly bias correction (24 values per market)
```

**Key innovation: double seasonal calibration**
- Holdout SPRING (train Jul'22–Jan'24, val Feb–Jun'24) → spring weights
- Holdout WINTER (train Jul'22–Jun'23, val Jul'23–Jan'24) → winter weights
- Base models retrained on all training data; final prediction uses the average of the spring and winter regime weights and hourly bias corrections → **−2.74 RMSE vs baseline**

---

## Key Innovations

| Step | Innovation | RMSE gain |
|------|-----------|-----------|
| v9 baseline | CatBoost + LightGBM + regime weights + HBC | - |
| v11 | Residual Stacking (39–44 sub-models) | −0.76 |
| v17 | STL decomposition as FR target | −1.84 |
| train_v4_dual_holdout | Double seasonal calibration (spring + winter) | −2.74 |

---

## Setup

```bash
uv sync
```

Raw data goes in `data/raw/` (gitignored): `x_train.csv`, `y_train.csv`, `x_test.csv`.

The training scripts read two feature lists, both committed in `outputs/`:
- `outputs/feature_selection_v5_fr.json`: FR feature list (used by all v11+ scripts)
- `outputs/uk_feature_research.json`: UK feature list

`notebooks/03_feature_selection.ipynb` regenerates them.

---

## Reproduce

```bash
# Full pipeline, double calibration (final submission)
python scripts/train_v4_dual_holdout.py

# Finals inference (pre-trained models + new test data)
python scripts/infer_live_finals.py
```

---

## Pipeline Evolution

| Script | Hackathon ID | Description | Val RMSE |
|--------|--------------|-------------|----------|
| `train_v1_baseline.py` | v9 | Baseline: 5 models, regime weights, HBC | ~26.1 |
| `train_v2_stacking_residual.py` | v11 | + Residual Stacking | ~25.3 |
| `train_v3_stl_target.py` | v17 | + STL target FR + coherent Fix2 | ~23.9 |
| `train_v4_dual_holdout.py` | attack_averaged | + Double seasonal calibration | **~23.4** |

> **Note on versioning**: during the hackathon, dozens of architectures were tried (v1 → v17, plus blends and ablations). Only the 4 milestone scripts above were kept for this public release. Historical docs ([docs/scores.md](docs/scores.md), [docs/findings.md](docs/findings.md)) still reference the original hackathon IDs (v9, v11, v13, v16, v17, …) to preserve the progression story with its specific RMSE deltas.

---

## File Structure

```
├── config.yaml                        # hyperparameters (CatBoost, LightGBM, XGB, DNN)
├── pyproject.toml                     # dependencies (managed with uv)
├── scripts/
│   ├── train_v1_baseline.py              # baseline: 5 models, regime weights, HBC
│   ├── train_v2_stacking_residual.py     # + Residual Stacking (SR)
│   ├── train_v3_stl_target.py            # + STL target FR
│   ├── train_v4_dual_holdout.py          # final submission: double seasonal calibration
│   ├── train_v4_dual_holdout_postcomp.py # full-data variant (post-competition)
│   ├── infer_live_finals.py              # finals inference (pretrained models)
│   └── eval_submissions.py               # compute RMSE on saved submissions
├── src/
│   ├── feature_engineering.py         # all feature construction
│   └── models/
│       ├── targets.py                 # FR/UK target definitions (STL, merit order)
│       ├── tree_models.py             # CatBoost, LightGBM, XGBoost wrappers
│       ├── elastic_net.py             # ElasticNet + Ridge fundamentals
│       ├── dnn.py                     # DNN[192,96] model
│       ├── ensemble.py                # regime-weighted ensemble + HBC
│       └── metrics.py                 # RMSE, sMAPE utilities
├── notebooks/
│   ├── 01_eda.ipynb                   # initial EDA
│   ├── 02_eda_deep_dives.ipynb        # deep-dive analyses (spark spread, regimes, spikes)
│   ├── 03_feature_selection.ipynb     # feature selection (generates required JSONs)
│   ├── 04_catboost_results.ipynb      # CatBoost feature sweep + Optuna results
│   ├── 05_basis_modeling.ipynb        # UK basis target modeling
│   └── 06_results_recap.ipynb         # final results recap
├── docs/
│   ├── scores.md                      # full submission history
│   ├── findings.md                    # key findings
│   ├── context.md                     # electricity market context
│   └── subject.md                     # competition brief
└── outputs/                           # gitignored except required files
    ├── feature_selection_v5_fr.json   # required by pipeline
    ├── uk_feature_research.json       # required by pipeline
    └── submission_attack_averaged.csv # final submission
```

---

## Domain Context

- **FR**: nuclear-dominated, SDAC coupled market (EPEX SPOT, clears 12:00 CET). STL trend decomposition removes the seasonal component from spot_la to create a stationary target.
- **UK**: gas/wind-dominated, separate auction (Nord Pool N2EX, clears 09:10 UK). Merit order cost (gas price / efficiency + emission price × 0.37) captures the marginal cost of gas generation.
- **RMSE penalizes spikes quadratically**, so getting spike hours right is critical. Quantile loss (0.6) for CatBoost improves spike coverage.
