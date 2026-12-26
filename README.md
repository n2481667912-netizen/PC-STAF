# PC-STAF

**Physically constrained spatiotemporal adaptive forecasting framework for horizontal displacement in intermittently monitored foundation pits**

The physically constrained spatiotemporal adaptive forecasting framework (PC-STAF) predicts horizontal displacement increments at forecast horizons of 1 and 3 calendar days. It combines dual-rate state estimation, gap-aware deformation rate correction and soft physical constraints across forecast horizons.

- **Results.** Open [Model Comparison.csv](Study/tables/Model%20Comparison.csv) or use the [table guide](#table-guide). The package includes 28 CSV files with the original numerical precision.
- **Replication.** The [quick start](#quick-start) describes how to reproduce the analysis with the archived model weights and forecasts.
- **Model fitting.** See [optional retraining](#optional-retraining) for instructions on fitting the three sequence models.

## Quick start

Extract the archive into a writable directory and run the commands from the directory containing `run.py`. The analysis regenerates the CSV files in `Study/tables/`. Use the copies in the original archive as reference values.

Use 64-bit Python 3.13. The reference run used Python 3.13.14. The root `requirements.txt` incorporates `PC-STAF/requirements.txt`. Together they specify NumPy 2.4.6, pandas 3.0.5, SciPy 1.18.0 and scikit-learn 1.9.0.

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py --workers 6
```

**Linux or macOS**

```bash
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --workers 6
```

With the specified dependencies installed, run `python run.py --workers 6`. Set `--workers 1` to reduce memory use. The analysis uses Python assertions for input and numerical checks.

### Analysis workflow

1. `PC-STAF/reproduce.py` computes Chengbei forecasts from the observations. `PC-STAF/check_sites.py` recomputes the Huangyan forecasts and compares both sites with the supplied paired predictions.
2. `Study/score.py` computes forecast errors, confidence intervals and early warning metrics, and performs paired statistical tests using the archived forecasts. `Study/verify.py` checks the scores and evaluates the saved LSTM and Transformer weights using NumPy.
3. `Study/twosites.py` summarizes performance at both sites. `Study/experiments/run_experiments.py` recalculates the Chengbei ablations, sensitivity analyses, grouped SHAP values, constraint effects and prediction intervals.
4. `Study/report.py` exports the 28 result tables. A successful run ends with `28 tables, 13141 rows.` followed by the output path.

The default workflow runs on the CPU using local files. Preserve the directory structure and original file encodings, including line endings, for checksum verification.

### Additional analyses

In the commands below, `python` denotes the interpreter in the active environment. In PowerShell, use `.\.venv\Scripts\python.exe` for the Python 3.13 environment created above.

| Goal | Command | Output or check |
| --- | --- | --- |
| Run only PC-STAF on Chengbei | `python PC-STAF/reproduce.py --workers 6` | `PC-STAF/results/predictions.csv` and `metrics.csv` |
| Check both sites after the preceding command | `python PC-STAF/check_sites.py` | Maximum absolute difference from the supplied paired forecasts |
| Also recompute the 11 reference baselines | `python run.py --workers 6 --check-baselines` | Checks the 11 models against their saved site and simulated warning predictions, then continues through the default analysis |

The 11 reference baselines are Ridge, SVR, ET, RF, Holt, LLT, Calendar OLS, Last Rate, Mean-3, GPR and GRU-gap. LSTM and Transformer bring the comparison to 13 baselines and 14 models including PC-STAF.

## Data and evaluation

Each forecast origin is defined by a monitoring point, a monitoring segment and an observation date. The response variable is the change in horizontal displacement from the forecast origin to the target date, expressed in millimetres. Positive values indicate movement toward the excavation. Evaluation requires an observed displacement on the target date within the same monitoring segment.

| Data | Coverage and interpretation |
| --- | --- |
| Chengbei observations | `PC-STAF/rear.csv` contains 377 observations from 10 monitoring points in Wenling, Zhejiang, from 15 January to 23 May 2026. The supplementary analyses read the same observations from `Study/input/rear.csv`. Both paths are required. |
| Development and evaluation | `Study/input/prefix.csv` contains 169 development observations through 19 March 2026. Rolling evaluation starts on 20 March. Of 186 candidate origins, 125 have at least one observed target and 71 have both targets. |
| Simulated monitoring gaps | `Study/input/origins.csv` lists the 186 observed origins and 594 simulated windows. Each window withholds observations for 1–19 consecutive days at one point, resulting in an observation interval of 2–20 days. Concurrent measurements at other points remain available. |
| Huangyan external evaluation | `Study/input/asof.csv` contains observations from 14 monitoring points through 3 March 2021, when monitoring resumed after a 27-day interval. `Study/input/truth.csv` contains the 28 corresponding observations at the two forecast horizons. |
| Simulated warnings | `Study/input/alarm/` contains 100 simulated 24-day trajectories, reference forecasts and decision settings. For each alarm criterion, 50 trajectories meet the criterion and 50 do not. The two criteria are an absolute cumulative displacement of at least 45 mm and an inward rate above 3 mm/day on each of three consecutive days. |

**Evaluation metrics.** Each distinct forecast target receives equal weight within a horizon. When several simulated windows correspond to the same target, they share its weight equally. At the 1-day horizon, 502 scored records correspond to 74 distinct targets. The mean absolute percentage error (MAPE) excludes zero observed increments. The primary coefficient of determination (R²) measures agreement between predicted and observed increments. The tables report R² for cumulative displacement separately.

**Configuration.** The PC-STAF reference configuration uses the eight most recent valid observations, equal weights for decay timescales of 1, 3, 7 and 14 days, and a soft constraint weight of 1,000. The short-term reference rate uses the four most recent qualifying intervals of at most three days. The rate threshold coefficient is 0.5. See [model.py](PC-STAF/pcstaf/model.py) and [fitting.py](PC-STAF/pcstaf/fitting.py). The baseline settings are in `Study/frozen_configurations.csv`, `Study/baselines.py` and `Study/train.py`.

### Post-gap rate correction

[Equation (24) and supplementary equations (S13) and (S14)](PC-STAF/pcstaf/rate_update.py) update the three-day forecast after the soft constraints in Eq. (23) have been applied. The one-day prediction is preserved. The two horizons remain 1 and 3 calendar days. For an eligible gap, the three-day increment equals the first-day increment plus twice the estimated mean daily increment over days 2 and 3. Equation (25) adds the resulting increment to the measured displacement at the forecast origin.

The rate calculation uses the current and preceding interval rates, four earlier short intervals, the lag of the most recent qualifying short interval, and daily monitoring report coverage. Growth above the projected first-day rate is allowed only with a positive local spatial correction, complete coverage and an interval of at most three days. Ineligible forecasts retain both increments from Eq. (23). The same update is called by the main predictor, the supplementary experiments and the grouped SHAP calculation. The ablation without gap-aware rate correction omits this update.

## Reference results

The following values correspond to `Model = PC-STAF` in [Model Comparison.csv](Study/tables/Model%20Comparison.csv). The table reports increment-based R² and root mean square error (RMSE) to three decimal places.

| Scenario | Horizon | Scored records | Distinct targets | Increment R² | RMSE (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| All observed origins | 1 day | 117 | 117 | 0.643 | 0.147 |
| All observed origins | 3 days | 79 | 79 | 0.675 | 0.276 |
| Common origins | 1 day | 71 | 71 | 0.604 | 0.138 |
| Common origins | 3 days | 71 | 71 | 0.702 | 0.276 |
| Simulated gaps | 1 day | 502 | 74 | 0.511 | 0.124 |
| Simulated gaps | 3 days | 430 | 61 | 0.518 | 0.282 |
| Daily monitoring | 1 day | 98 | 98 | 0.565 | 0.150 |
| Daily monitoring | 3 days | 76 | 76 | 0.674 | 0.281 |
| Resumed monitoring | 1 day | 19 | 19 | 0.670 | 0.131 |
| Resumed monitoring | 3 days | 3 | 3 | 0.153 | 0.075 |

The last four rows partition the observed origins by the most recent observation interval. The three scored 3-day forecasts following resumption were issued on 9 April 2026. Their RMSE is 39.55% below LLT and 29.31% below the variant without gap-aware rate correction. These two comparisons use different denominators.

The analysis groups paired differences in squared error by forecast origin date. After Holm correction within each scenario and horizon, PC-STAF has a significantly lower mean squared error (MSE) than the corresponding baseline in 57 of 78 comparisons at the 0.05 significance level. In the simulated warning evaluation, PC-STAF achieves F1 scores of 0.962 for cumulative displacement and 0.893 for sustained deformation rate.

The run writes detailed checks to `Study/results/evaluation/verification.json` and `Study/results/evaluation/crosscheck.json`. It also creates `Study/results/experiments/` and `Study/TwoSites/raw/`. Use the unrounded values from the archived CSV files for numerical comparisons.

## Table guide

All links in the next two tables point to [Study/tables/](Study/tables/). The files are UTF-8 CSVs. Use the named filters to reproduce the rows shown in the manuscript. Files can contain additional configurations and evaluation subsets.

| Manuscript location | Result files | What to select |
| --- | --- | --- |
| Tables 3–5 | [Model Comparison.csv](Study/tables/Model%20Comparison.csv), [RMSE Reductions.csv](Study/tables/RMSE%20Reductions.csv) | Select `All observed origins`, `Common origins` or `Simulated gaps`, respectively. Split by `Horizon (days)`. |
| Table 6 | [Model Comparison.csv](Study/tables/Model%20Comparison.csv) | Select `Daily monitoring` and `Resumed monitoring`. For each group and horizon, compare PC-STAF with the baseline with the highest increment-based R². |
| Table 7 | [Module Ablation.csv](Study/tables/Module%20Ablation.csv) | The full model and 14 variants at each horizon. [Structural Ablation.csv](Study/tables/Structural%20Ablation.csv) provides the wider set of comparisons by scope. |
| Table 8 | [Input Ablation.csv](Study/tables/Input%20Ablation.csv) | Compare `full` with `G1` through `G6` at each horizon. |
| Table S6 | [Paired Tests.csv](Study/tables/Paired%20Tests.csv) | Use the two-sided and Holm-adjusted p-values by scenario, horizon and baseline. |
| Table S7 | [Confidence Intervals.csv](Study/tables/Confidence%20Intervals.csv) | Read the lower and upper bounds of the 95% confidence intervals for MAE and RMSE. |
| Table S8 | [Interval Calibration.csv](Study/tables/Interval%20Calibration.csv), [Interval Coverage.csv](Study/tables/Interval%20Coverage.csv), [Prediction Intervals.csv](Study/tables/Prediction%20Intervals.csv) | Select `Nominal coverage (%) = 95`. The first two files report calibration and coverage. The third lists individual predictions and bounds. |
| Table S9 | [Constraint Effects.csv](Study/tables/Constraint%20Effects.csv), [Common Origins.csv](Study/tables/Common%20Origins.csv) | Compare `L0` with `base` within each observed pattern and horizon. The second file gives the 71 individual origins. |
| Table S10 | [Warning settings](Study/input/alarm/candidate.json), [score.py](Study/score.py) | The simulation inputs and the two decision rules are described in the supplementary table. See the function *warning* for their implementation. |
| Table S11 | [model.py](PC-STAF/pcstaf/model.py), [fitting.py](PC-STAF/pcstaf/fitting.py), [rate_update.py](PC-STAF/pcstaf/rate_update.py) | State estimation, rate correction, cross-horizon constraints and the adaptive update. |
| Table S12 | [Grouped SHAP.csv](Study/tables/Grouped%20SHAP.csv) | Select `Equal weight per target` and compare both backgrounds. Include the three main scenarios and `Resumed monitoring`. |
| Tables S13–S14 | [Sensitivity.csv](Study/tables/Sensitivity.csv), [Parameter Ranges.csv](Study/tables/Parameter%20Ranges.csv) | In `Sensitivity.csv`, use the first three scenarios listed above. For S13 select `Joint constraint weight`. For S14 use `base`, the four single timescales, the two unequal weighting schemes, the six short-interval and threshold variants, and the six noise and initialization variants. |
| Table S15 | [Table S15.csv](Study/tables/Table%20S15.csv), [Warning Performance.csv](Study/tables/Warning%20Performance.csv) | S10 describes the simulation and decision rules. See `Study/input/alarm/candidate.json` and `warning()` in `Study/score.py`. Both CSVs contain results for the two warning criteria. |

The remaining files support checks of the forecasts, site comparisons and repeated runs.

| Use | Result files |
| --- | --- |
| Trace individual forecasts from issue to scoring | [All Origins.csv](Study/tables/All%20Origins.csv), [Scored Forecasts.csv](Study/tables/Scored%20Forecasts.csv), [Forecast Details.csv](Study/tables/Forecast%20Details.csv) |
| Compare the two sites and inspect their observed targets | [Site Comparison.csv](Study/tables/Site%20Comparison.csv), [Chengbei Evaluation.csv](Study/tables/Chengbei%20Evaluation.csv), [Huangyan Forecasts.csv](Study/tables/Huangyan%20Forecasts.csv) |
| Check model variability and neural network training | [Metrics by Seed.csv](Study/tables/Metrics%20by%20Seed.csv), [Variation Across Seeds.csv](Study/tables/Variation%20Across%20Seeds.csv), [Training Loss.csv](Study/tables/Training%20Loss.csv) |
| Inspect warning results by seed and the LSTM and Transformer trajectory records | [Warnings by Seed.csv](Study/tables/Warnings%20by%20Seed.csv), [Warning Cases.csv](Study/tables/Warning%20Cases.csv) |

## Files required for replication

- [PC-STAF/pcstaf/](PC-STAF/pcstaf/) implements the forecasting model. [Study/experiments/](Study/experiments/) implements the additional analyses. `Study/reports.csv` lists 94 monitoring report dates used by the experiment scripts.
- [Study/input/](Study/input/) holds the observation series, baseline predictions, target records, warning inputs and integrity manifest. In particular, `alarm/pc.npy` and `alarm/issued.npz` supply the PC-STAF and reference baseline forecasts for the warning evaluation.
- [Study/results/](Study/results/) includes `GRU_replay/`, `LSTM/` and `Transformer/`. Keep these directories for the default run. They contain model-specific forecasts, input indices and verification records. The LSTM and Transformer directories also contain the weights for each seed.

The baseline networks and weights are unchanged. In each archived model directory, the field *training_inputmanifest* records the original training manifest checksum. The field *inputmanifest* identifies the current evaluation package, including the revised PC-STAF reference outputs. In [paired.csv](Study/input/paired.csv), the *direction* column holds the final PC-STAF prediction. The *original* column and the rows labelled *Original weighting* in the input checks are retained for historical comparison. The manuscript metrics use the PC-STAF rows in the result tables.

## Optional retraining

For a new training run, extract the archive into a separate working directory. Move `GRU_replay/`, `LSTM/` and `Transformer/` out of `Study/results/` in that working directory. The training script creates a new output directory for each model.

1. Using the Python 3.13 environment from the quick start, run `python Study/train.py GRU_replay`.
2. In a separate Python 3.12.10 environment, install NumPy 1.26.4 and PyTorch 2.8.0. The reference runs used the CPU. From the same project root, run `python Study/train.py LSTM` and then `python Study/train.py Transformer`.
3. Return to the Python 3.13 environment and run `python run.py --workers 6` to score the newly fitted models and regenerate the tables.

Each model uses ten random seeds (42 and 0 through 8). The archived `sealed.json` files record model settings, software versions and checksums. The `training_source_sha256` field identifies the script used to fit the archived models. The `script` field identifies the copy of `Study/train.py` distributed with this package.
