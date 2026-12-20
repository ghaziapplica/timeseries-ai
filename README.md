# TimeSeries AI

Phase 2C combines a read-only research dashboard with session-local exploration, imputation, forecasting and model comparison.
Run from the project root with the existing .venv (tested on Python 3.14).

```sh
cd web_app
../.venv/bin/python -m pip install -r requirements.txt
../.venv/bin/python verify.py
../.venv/bin/python test_live.py
../.venv/bin/python test_recovery.py
../.venv/bin/python test_forecast.py
../.venv/bin/python -m streamlit run app.py --server.address localhost
```

Open http://localhost:8501. The bundled data directory is sufficient. For a future Cloud app use web_app/app.py and its adjacent requirements. If running from the repository root, Streamlit looks for .streamlit/config.toml in that root.

The five source CSVs are copies from corrected_experiment. Summary and selection exports contain rounded values. research.py joins full precision scores by scenario, imputation and model. The fixed validation winner minimizes mean validation MAE. The strongest fixed test result and per-scenario oracle use hindsight. Top metrics always average all six scenarios. Filters affect the tables, charts and filtered downloads below them.

Optional local refresh of hourly.csv uses ../.venv/bin/python prepare.py from this folder with the raw household_power_consumption.txt in the parent directory. Only observed readings contribute to hourly means. Size and count track total and observed minutes. No research script is required at runtime.

## Live workflow

Open Upload Dataset and select the sample or upload a UTF-8 CSV/TXT file (256 MB locally). Use a header and comma, tab or semicolon separators. Confirm the date order, optional separate time, target, unit and resolution. Analyze Dataset saves an in-memory workspace for this session. Reset Dataset clears it. A new file or configuration invalidates the previous analysis. Reloading the browser can end the session.

Auto accepts a majority interval when all gaps are exact multiples of it. Select a known interval to override inference, or Unknown to leave irregular records unexpanded. Expected grids above five million steps are rejected. Duplicate timestamps use their observed mean before optional resampling. Simulation works on the full processed series. Random selection rounds to the nearest observed count. Block selection uses whole non-overlapping blocks and can fall short of the requested percentage. Restore discards the simulated copy. Charts use the selected date range and calendar profiles use observed values. Forecasting consumes the aligned Phase 2B outputs.

The live tests use the compact sample and synthetic edge cases. They additionally compare hourly means against the raw UCI file when present. Memory use depends on file contents, grid size and concurrent sessions.

## Imputation

For the classroom example use the hourly sample and keep the original frequency. In Data Exploration select continuous blocks, 10%, length 6 and seed 42. Generate missing data, continue to imputation and compare all methods with period 24 and five neighbors.

The live experiment uses the current processed series. It leaves pre-existing gaps intact before simulation. Training ends at floor(0.70 × length) and validation ends at floor(0.85 × length). Mean, median and the calendar-feature KNN imputer fit only damaged training data. Forward fill and seasonal fallback use past readings. All methods leave the leading unobserved prefix unresolved. KNN reuses identical calendar queries, limits distance chunks and accepts up to 300,000 steps with gaps. For larger files configure hourly or daily output and simulate again.

Coverage includes natural and artificial gaps. MAE and RMSE use only artificially hidden validation steps estimated by every executed method. Test values never select a method. The ranking can differ from the offline experiment and does not measure forecasting error. An individual run exports that method only. Compare All retains five aligned series in the workspace. Changing the analysis, generating or restoring gaps, resetting imputation or changing the imputer configuration clears previous results. Timeline filters affect plots only. CSV data are generated in memory on demand.

## Live forecasting

After imputation open AI Forecasting, choose Automatic Model Selection, Quick Demonstration or Manual Model Selection and run once. The session retains the selected fitted estimator and all candidate scores. Clearing or replacing recovery invalidates its training outputs. Changing model settings clears prior training results. Forecasting is limited to 75,000 regular time steps. Aggregate large files before imputation. The worker control sets estimator n_jobs where supported. Numerical libraries may also manage internal threads.

The split is chronological, with boundaries at floor(0.70 × length) and floor(0.85 × length). Each training label comes from the corresponding imputed series. Validation and testing use genuine original labels, including hidden observations, wherever all imputed lag inputs exist. The model never sees the current label as a feature. Ranking uses unrounded validation MAE and stable method order (Forward Fill, Mean, Median, Seasonal Fill, KNN), then Linear Regression, Random Forest, XGBoost and SVR. Manual selection has one candidate. Test diagnostics never rerank candidates. Naive MAE averages errors across available imputations. The plotted naive line uses the selected method only.

Historical predictions are rolling one-step forecasts. Recursive future forecasts start after the series ends and reuse the selected training model without refitting. Downloaded files record mode on every row and JSON configuration on the first row. The optional benchmark.py runs both modes on the bundled sample at 10% block missingness, six steps and seed 42. Its reports directory contains separate demonstration outputs and is never used to supply live predictions.
