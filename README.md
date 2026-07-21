# WiMANS End2End

Exploratory pipeline for CSI-based multi-user activity analysis using WiMANS `.mat` traces and videos.

The original notebook remains in `main.ipynb`. The reusable code lives under `src/wimans_pipeline`, with runnable scripts in `scripts/`.

## What This Repo Does

The project evaluates whether Wi-Fi CSI amplitude signals can produce interpretable motion components in multi-user scenes. The current workflows support:

- loading WiMANS `.mat` traces;
- extracting CSI amplitude;
- estimating sampling rate from `timestamp_low`;
- separating components with PCA, FastICA, and Correlation Grouped ICA;
- filtering, windowing, feature extraction, and K-Means clustering;
- comparing method and window effects fairly;
- generating CSV, Markdown, PNG, and PDF reports.

Important limitation: these experiments do **not** prove that one estimated component equals one physical user. There is no individual component-level ground truth.

## Data Layout

Expected dataset layout:

```text
data/
+-- annotation.csv
+-- ACT_100_10/
|   +-- act_100_10.mat
|   +-- act_100_10.mp4
+-- ACT_100_36/
|   +-- act_100_36.mat
|   +-- act_100_36.mp4
+-- ACT_10_9/
    +-- act_10_9.mat
    +-- act_10_9.mp4
```

`act_10_9` is annotated as:

```text
environment: classroom
wifi_band: 2.4 GHz
number_of_users: 3
user_1_activity: stand_up
user_2_activity: nothing
user_3_activity: walk
```

If `act_10_9` is not present locally, place:

```text
data/ACT_10_9/act_10_9.mat
data/ACT_10_9/act_10_9.mp4
```

Raw dataset files may be large and may have licensing constraints. Do not commit new raw data unless that is intentional for your project.

## Setup

Create a fresh environment. Do not rely on an existing `.venv` copied from another machine.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[notebook]"
.\.venv\Scripts\python.exe -m pip install pytest
```

Alternatively:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install pytest
```

If plotting fails with `No module named 'matplotlib.pyplot'`, repair the active environment:

```powershell
python -m pip install --ignore-installed --no-deps matplotlib
```

## Run A Single Experiment

Default FastICA pipeline:

```powershell
python scripts\run_experiment.py --label act_10_9 --output-dir output\act_10_9
```

Example output:

```text
output/act_10_9/act_10_9_ica_components.png
output/act_10_9/act_10_9_ica_component_1_clusters.png
```

Run without plots:

```powershell
python scripts\run_experiment.py --label act_10_9 --no-plots
```

## Run The Fair Comparison

This is the recommended comparison when evaluating method effects separately from window effects.

```powershell
python scripts\run_fair_comparison.py --label act_10_9 --seeds 20 --output-dir results/fair_comparison_act_10_9
```

The six fixed configurations are:

| ID | Method | Window | Step |
|---|---|---:|---:|
| E1 | PCA | 50 | 25 |
| E2 | PCA | 25 | 12 |
| E3 | FastICA | 50 | 25 |
| E4 | FastICA | 25 | 12 |
| E5 | Correlation Grouped ICA | 50 | 25 |
| E6 | Correlation Grouped ICA | 25 | 12 |

All configurations use:

- CSI amplitude;
- same loader;
- same preprocessing;
- same Butterworth filter;
- same normalization;
- same feature extraction;
- K-Means with `k=3`;
- `n_components=3`;
- same component-selection rule;
- same outlier handling.

`k=3` and `n_components=3` use oracle information from the annotation.

Generated files:

```text
results/fair_comparison_act_10_9/
├── raw_runs.csv
├── aggregated_metrics.csv
├── method_effects.csv
├── window_effects.csv
├── fair_comparison_report.md
├── fair_comparison_manifest.json
├── methods_comparison.png
├── window_comparison.png
├── stability_comparison.png
├── independence_comparison.png
└── runtime_comparison.png
```

## Generate A PDF Report

A PDF findings report for `act_10_9` can be generated from the fair-comparison outputs and plots. The current generated report is:

```text
results/fair_comparison_act_10_9/act_10_9_findings_report.pdf
```

It summarizes the six configurations, method/window effects, limitations, and visual diagnostics.

## Run The Larger Comparison

The broader comparison runner produces more extensive reports for baseline and optimized pipelines:

```powershell
python scripts\run_comparison.py
```

Outputs are written to:

```text
results/comparison/
```

Use this for thesis-style reporting. Use `run_fair_comparison.py` for controlled method/window comparisons.

## Tests

Run:

```powershell
python -m pytest tests
```

Current test coverage includes:

- component alignment with Hungarian matching and sign correction;
- ARI stability;
- independence metrics;
- reconstruction error behavior;
- aggregation behavior;
- report generation.

## Interpretation Notes

- Do not interpret Silhouette alone as proof of user separation.
- Do not label components as `user_1`, `user_2`, or `user_3`.
- Use terms like `component 1`, `component 2`, `component 3`, or `estimated source`.
- Correlation Grouped ICA does not reconstruct the original full CSI feature matrix in the fair comparison, so its reconstruction error is reported as `N/A`.
- A good result means better internal separation/clustering evidence, not verified physical user identity.

## Git Hygiene

Recommended code commit set:

```text
.gitignore
README.md
pyproject.toml
requirements.txt
src/
scripts/
tests/
```

Generated outputs are usually not committed unless this repository is also being used as a thesis artifact archive:

```text
output/
results/
```

Raw datasets should only be committed if file size, licensing, and project policy allow it:

```text
data/ACT_10_9/
```
