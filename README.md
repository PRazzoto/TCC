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

## Run The Multiuser Activity-Separation Pilot

The `act_10_9` pilot separates reproducible activity-related components with
SOBI consensus and evaluates them against a manual video timeline. FastICA,
PCA, and Correlation Grouped ICA are run through the same preprocessing and
three-dimensional whitening protocol.

```powershell
python scripts/run_multiuser_pilot.py `
  --label act_10_9 `
  --timeline annotations/act_10_9_activity_timeline.csv `
  --methods pca fastica correlation_grouped_ica sobi `
  --output-dir results/multiuser_pilot_act_10_9
```

The runner writes compressed raw candidates, candidate metadata, aligned
similarities, medoid consensus components, automatic activity assignments,
validation/stability metrics, a temporal overlay, a manifest, and Markdown/PDF
reports. Activity labels are loaded only after candidate generation and
consensus extraction. `n_components=3` and the two target activities remain
explicit oracle settings; the results must not be described as verified
physical-user identity.

## Run The Enhanced Multi-View Pilot

The enhanced study preserves complex CSI, evaluates fixed phase/spatial
representations, performs label-free stream quality selection, and compares
SOBI with joint nine-view IVA-G. It uses `act_10_9` for development,
`act_100_36` for unchanged same-activity validation, and `act_100_10` as a
changed-activity stress test.

```powershell
python scripts/run_enhanced_multiuser_pilot.py `
  --development act_10_9=annotations/act_10_9_activity_timeline.csv `
  --validation act_100_36=annotations/act_100_36_activity_timeline.csv `
  --stress-test act_100_10=annotations/act_100_10_activity_timeline.csv `
  --output-dir results/enhanced_multiuser_pilot
```

The checked timelines were derived from timestamped 20 FPS contact sheets.
Walking spans every frame in all three recordings, and rotation spans every
frame in `act_100_10`; interval ROC-AUC and average precision are therefore
undefined for those continuous activities and are intentionally reported as
`N/A`. The enhanced evaluator uses spectral periodicity for continuous-motion
assignment and permutation significance only for the localized stand-up event.

To regenerate annotation contact sheets:

```powershell
python scripts/extract_video_contact_sheets.py `
  --video data/ACT_10_9/act_10_9.mp4 `
  --output-dir output/video-annotation/act_10_9 `
  --fps 20
```

## Software-only movement enhancement

The movement-focused study treats the stationary participant as a video
negative control and assigns only the two moving participants. CSI separation
is label-blind; fixed video ROIs are used only for evaluation. Because all
three clips were examined during development, its conclusions are exploratory.

```powershell
python scripts/run_movement_enhancement.py `
  --development act_10_9=annotations/act_10_9_activity_timeline.csv `
  --replication act_100_36=annotations/act_100_36_activity_timeline.csv `
  --stress-test act_100_10=annotations/act_100_10_activity_timeline.csv `
  --roi-config annotations/movement_video_rois.csv `
  --output-dir results/movement_enhancement `
  --runs 20 `
  --permutations 199
```

Each recording directory contains the frame-rate and CSI-rate motion
references, an ROI overlay, separated components, assignment matrices,
stability diagnostics, raw NPZ arrays, and a temporal overlay. Cross-recording
CSV summaries, a deterministic manifest, and Markdown/PDF reports are written
to the top-level output directory. Existing experiment outputs are not changed.

## Run the evaluation-integrity re-score

This phase replaces fixed path-covering video ROIs with seven person-specific
keyframes per participant, reads decoded-frame presentation timestamps from
FFmpeg, applies one pooled normalization scale per recording, and re-scores the
saved B0-B2, M1-M5, and A1 component arrays. It does not invoke a separator or
modify `results/movement_enhancement`.

```powershell
python scripts/run_evaluation_integrity.py `
  --development act_10_9=annotations/act_10_9_activity_timeline.csv `
  --replication act_100_36=annotations/act_100_36_activity_timeline.csv `
  --stress-test act_100_10=annotations/act_100_10_activity_timeline.csv `
  --roi-keyframes annotations/movement_video_roi_keyframes.csv `
  --frozen-results-dir results/movement_enhancement `
  --output-dir results/evaluation_integrity `
  --bootstrap-runs 1999 `
  --permutations 999
```

The output contains corrected reference arrays and traces, interpolated ROI
tracks, PTS diagnostics, overlay videos/contact sheets, integrity gates,
seven-offset assignment tables, deterministic circular-block intervals and
shift tests, frozen-array hashes, stability corrections, and Markdown/PDF
reports. A failed video-reference gate still exports diagnostic CSI scores but
forces the corresponding conclusion to `unevaluable`.

## Run the successful video-guided separator

The guided study fits person-specific CSI movement traces using purged,
out-of-fold video calibration. It is explicitly a calibrated method rather
than blind deployment-time separation.

```powershell
python scripts/run_guided_separation.py `
  --development act_10_9=annotations/act_10_9_activity_timeline.csv `
  --replication act_100_36=annotations/act_100_36_activity_timeline.csv `
  --stress-test act_100_10=annotations/act_100_10_activity_timeline.csv `
  --roi-keyframes annotations/movement_video_roi_keyframes.csv `
  --output-dir results/guided_separation `
  --bootstrap-runs 1999
```

The frozen receiver-ratio/PLS configuration succeeds on development and the
unchanged-activity replication under purged cross-validation, all admissible
retrained circular shifts, and +/-3-frame timing checks. The changed-activity
stress test remains a documented failure. See
`docs/SEPARATION-EXPERIMENT-JOURNAL.md` for the complete search history and
rejected alternatives.

## Run the cross-recording label-free benchmark

The multi-recording benchmark is separate from the video-guided experiment. It
uses activity annotations only to define a balanced evaluation population and
to score already-fitted clusters. Feature construction, scaling, PCA, nonlinear
embedding, and K-Means never receive activity labels.

Download the three-user development population:

```powershell
python -m pip install kagglehub
python scripts/download_wimans_benchmark_subset.py `
  --users 3 `
  --output-dir data/wimans_subset `
  --workers 4
```

Run the development benchmark:

```powershell
python scripts/run_unsupervised_benchmark.py `
  --subset-dir data/wimans_subset `
  --output-dir results/unsupervised_benchmark `
  --permutations 999
```

The confirmatory population contains two, four, and five simultaneous users
and was frozen before its CSI files were inspected:

```powershell
python scripts/download_wimans_benchmark_subset.py `
  --users 2 4 5 `
  --output-dir data/wimans_generalization_holdout `
  --workers 2

python scripts/run_unsupervised_holdout.py `
  --subset-dir data/wimans_generalization_holdout `
  --output-dir results/unsupervised_generalization_holdout `
  --permutations 1999 `
  --stability-runs 10
```

Audit label-free per-recording confidence without changing the frozen cluster
assignments:

```powershell
python scripts/run_unsupervised_confidence_audit.py `
  --feature-matrix results/unsupervised_generalization_holdout/holdout_feature_matrix.npz `
  --selection-csv data/wimans_generalization_holdout/benchmark_selection.csv `
  --output-dir results/unsupervised_confidence_audit `
  --stability-runs 10 `
  --permutations 1999
```

The confidence score combines label-free agreement across random t-SNE
initializations with the assigned-cluster centroid margin. It is an abstention
and diagnostic signal, not a calibrated activity probability. The audit writes
per-recording scores, selective-recovery tables, confidence-association tests,
and `confidence_selective_recovery.png`. The exhaustive
development searches and rejected consensus variants are preserved under
`results/unsupervised_refinement_search_*`,
`results/unsupervised_consensus_refinement*`, and
`results/unsupervised_seed_consensus_search`.

This benchmark tests discovery of a shared activity performed by multiple
people. It must not be described as person-specific separation of different
simultaneous activities.

## Run the inductive few-shot recognizer

This phase converts the label-free motion signature into a model that can
process one new recording without rebuilding an embedding from the target
batch. Encoder, anonymous clusters, confidence, and open-set distance are fit
without activity labels. Labels are used only by the explicit 1/3/5-shot
activity-naming layer and by development scoring.

Select encoder, naming layer, and deployment scope on the 378-recording
three-user development population:

```powershell
python scripts/search_inductive_recognition.py `
  --feature-matrix results/unsupervised_benchmark_v2/unlabeled_feature_matrix.npz `
  --selection-csv data/wimans_subset/benchmark_selection.csv `
  --output-dir results/inductive_recognition_search
```

Apply the frozen per-domain model to the previously inspected 972-recording
population. This result is post-hoc and is not a new confirmatory test:

```powershell
python scripts/run_inductive_recognition.py `
  --calibration-runs 20 `
  --permutations 1999
```

The primary fixed calibration run recovered 30.3%, 41.5%, and 43.9% of
activities with 1, 3, and 5 labeled examples per activity/domain,
respectively, versus 11.1% random chance. Five-shot recovery was 30.7% at
2.4 GHz and 57.2% at 5 GHz. The best-confidence quarter reached 54.5%, but
confidence is a ranking signal, not a calibrated probability.

The development-only leave-one-activity-out rejection reached 55.4% balanced
accuracy, so open-set rejection remains experimental. Deterministic packet
loss tests and their limitations are stored under
`results/inductive_recognition/development_validation/`.

Recognize a single WiMANS-format amplitude file with the frozen model for its
room/band and a chosen 1/3/5-shot recognizer:

```powershell
python scripts/predict_inductive_activity.py `
  data/wimans_generalization_holdout/wifi_csi/amp/act_7_46.npy `
  --model results/inductive_recognition/models/classroom_2_4ghz_unlabeled.npz `
  --recognizer results/inductive_recognition/models/classroom_2_4ghz_5shot_recognizer.npz
```

The JSON response retains the candidate activity even when the experimental
distance gate returns `uncertain`, and includes label-free CSI quality
indicators. This workflow recognizes the collective activity associated with
a recording; it does not identify which physical person generated a component.

Google Colab reproduction is available in
`notebooks/WIMANS_RECONHECIMENTO_INDUTIVO_COLAB.ipynb`. The notebook can reuse
the frozen artifacts or, through explicit flags, download the WiMANS subsets,
rebuild features, repeat development-only selection, and run the post-hoc
evaluation.

## Test amplitude plus sanitized CSI phase

The phase experiment starts from the official raw complex WiMANS MAT traces.
It never uses raw `angle(CSI)` directly: packet-common rotation is cancelled,
adjacent-subcarrier phase is circularly centred, and wrap-safe chord distance
to the recording centre is used as the motion signal. Activity labels do not
enter this extraction.

Download the raw traces aligned to the frozen development and evaluation
populations:

```powershell
python scripts/download_wimans_raw_subset.py `
  --subset-dir data/wimans_subset `
  --selection-csv data/wimans_subset/benchmark_selection.csv

python scripts/download_wimans_raw_subset.py `
  --subset-dir data/wimans_generalization_holdout `
  --selection-csv data/wimans_generalization_holdout/benchmark_selection.csv
```

Build the two aligned multimodal archives:

```powershell
python scripts/build_phase_recognition_features.py `
  --subset-dir data/wimans_subset `
  --amplitude-features results/unsupervised_benchmark_v2/unlabeled_feature_matrix.npz `
  --selection-csv data/wimans_subset/benchmark_selection.csv `
  --output results/phase_recognition_features/development_phase_fusion_features_v2.npz

python scripts/build_phase_recognition_features.py `
  --subset-dir data/wimans_generalization_holdout `
  --amplitude-features results/unsupervised_generalization_holdout/holdout_feature_matrix.npz `
  --selection-csv data/wimans_generalization_holdout/benchmark_selection.csv `
  --output results/phase_recognition_features/evaluation_phase_fusion_features_v2.npz
```

Select only on development, then apply the frozen choice externally:

```powershell
python scripts/search_phase_recognition.py `
  --feature-matrix results/phase_recognition_features/development_phase_fusion_features_v2.npz `
  --selection-csv data/wimans_subset/benchmark_selection.csv `
  --output-dir results/phase_recognition_search_v2 `
  --calibration-runs 5 `
  --calibrator-runs 10

python scripts/run_inductive_recognition.py `
  --development-features results/phase_recognition_features/development_phase_fusion_features_v2.npz `
  --development-selection data/wimans_subset/benchmark_selection.csv `
  --evaluation-features results/phase_recognition_features/evaluation_phase_fusion_features_v2.npz `
  --evaluation-selection data/wimans_generalization_holdout/benchmark_selection.csv `
  --encoder-search-manifest results/phase_recognition_search_v2/search_manifest.json `
  --calibrator-search-manifest results/phase_recognition_search_v2/calibrator_manifest.json `
  --scope-search-manifest results/phase_recognition_search_v2/scope_manifest.json `
  --output-dir results/phase_recognition `
  --calibration-runs 20 `
  --permutations 1999 `
  --skip-packet-loss-validation
```

Run the representation/calibrator controls and produce the paired report:

```powershell
python scripts/run_phase_diagnostic_controls.py
python scripts/summarize_phase_recognition.py
```

The selected fusion reached 31.58%, 43.72%, and 44.65% at 1/3/5-shot, versus
30.35%, 41.46%, and 43.93% for amplitude. With the same prototype calibrator,
phase reached 45.58% at 5-shot, a +1.65-point representation effect. The
primary paired interval includes zero, so this is a modest post-hoc improvement,
not a conclusive universal gain. Detailed outputs are in
`results/phase_recognition_comparison/` and the Portuguese PDF is
`docs/RESUMO-RESULTADOS-WIMANS-PT-BR.pdf`.
