# Explaining forecasts and anomaly alerts

## Which notebook should I open?

| Notebook | Question it answers | Kernel and inputs | Start at |
| --- | --- | --- | --- |
| [`m5_forecasting.ipynb`](../Kumo-Forecast/examples/m5_forecasting.ipynb) | How accurate was a forecast of daily unit sales for one Walmart item in one store, and which earlier dates mattered for a forecast day you pick? | Kernel `kumo-forecast-cpu`. An M5 run that you save. | Section 1, "Sales history". The explanation starts in section 5, "Which earlier dates mattered for a forecast day?" |
| [`m5_feature_attribution.ipynb`](../Kumo-Forecast/examples/m5_feature_attribution.ipynb) | Which inputs (sales, price, SNAP benefit days and calendar events) influenced the same forecast, and how did that change from the first forecast day to the last? | Kernel `kumo-forecast-cpu`. The same M5 run. | Section 1, "What the model saw and what it forecast". Section 2 checks that the explanation belongs to that forecast. |
| [`mtsbench_anomaly_detection.ipynb`](../Kumo-Anomaly/examples/mtsbench_anomaly_detection.ipynb) | What drove this alert, and how does it compare with a false alert? | Kernel `kumo-anomaly-cpu`. An mTSBench run that you save. | Section 1, "Find and check your saved run". Section 4, "The two alerts side by side", compares the two alerts. |

**You need a saved run first.**
The repository ships no run, no notebook outputs and no script that makes a run.
Each notebook needs one saved run that you make yourself with the SDK, the pretrained checkpoint and the dataset, preferably on a CUDA GPU.
The contract for each run, meaning the files it holds, their columns and the steps that make each file, is in "Input files: the run folder" in `m5_forecasting.ipynb` for both M5 notebooks, and in "Before you run it" in the anomaly notebook.
Without a run, each notebook stops at its first check, with a message that names the missing folder or file.

Once you have a run, each notebook reads it offline on a CPU, with no GPU, model weights or network connection, and computes every result from it.
Open each notebook from the `examples/` folder of its package: `Kumo-Forecast/examples/` for the two M5 notebooks and `Kumo-Anomaly/examples/` for the anomaly notebook.
The two M5 notebooks share one kernel and one run, and neither needs the other to run first.
The anomaly notebook has its own kernel.
The "Before you run it" sections of `m5_forecasting.ipynb` and the anomaly notebook give the commands that create each kernel.

## Inputs

Each notebook reads one run folder.
Run folders hold data-derived files, so they stay out of version control: the `artifacts_*/` rule in `.gitignore` excludes the default locations below.

| Notebook | Default run location | To read a run from elsewhere | Data source | Model |
| --- | --- | --- | --- | --- |
| Both M5 notebooks | `Kumo-Forecast/examples/artifacts_m5_forecasting/<run>/` | `M5_RUN_DIR` (the run folder itself) | The M5 competition data on Kaggle | The pretrained Kumo-Forecast checkpoint (see [Model Weights](../Kumo-Forecast/README.md#model-weights)) |
| `mtsbench_anomaly_detection.ipynb` | `Kumo-Anomaly/examples/artifacts_mtsbench/runs/<run>/` | `KUMO_MTSBENCH_ROOT` (the folder that holds `runs/`) and `KUMO_MTSBENCH_RUN` (the run folder's name) | The series `MSL_T-13` of the [mTSBench dataset](https://huggingface.co/datasets/PLAN-Lab/mTSBench) on Hugging Face | [`nvidia/Kumo-Anomaly`](https://huggingface.co/nvidia/Kumo-Anomaly) (see [Pretrained Weights](../Kumo-Anomaly/README.md#pretrained-weights)) |

The two M5 notebooks read the run folder that "Input files: the run folder" in `m5_forecasting.ipynb` describes: the daily series, the model input for each forecast origin, every daily forecast, the method choice, the SDK's explanation folders, and a `manifest.json` with the SHA-256 of every other file, which both notebooks check.
If `artifacts_m5_forecasting/` holds several run folders, they read the newest, by the `started_utc` in each `manifest.json`.

The anomaly notebook reads three CSV files from `results/` in its run folder, and an optional `manifest.json`:

- `kumo_sdk_test.csv`: the frame that `perform_anomaly_analysis_with_diffusion` returns for the test split with `ADDiffusionConfig(explain=True)` and the SCS threshold, with the split's `timestamp` first and its `is_anomaly` labels last.
- `test_model_input_scaled.csv` and `test_reconstruction.csv`: the `target` and `recon` arrays of `inference_ad_tesseract2_mp` on the same input, with `timestamp` first.
- `manifest.json`: the SHA-256 of each file under `artifacts_sha256`, which the notebook checks, and the `dataset` and `model` sources, which it prints.

The notebook's "Before you run it" section gives every column and step.
If a file is missing, the notebook's first check stops with a message that names it.

## Four kinds of explanation

The notebooks show four kinds of explanation, and each answers its own question.

| Kind | What it explains | The question it answers | How you ask the SDK for it | Where to see it |
| --- | --- | --- | --- | --- |
| Direct attribution | A Kumo direct forecast | Which earlier days, and which inputs, moved each forecast day? | `ForecastingConfig(interpretability=True)` | `m5_forecasting.ipynb` section 5, and `m5_feature_attribution.ipynb` sections 3 to 6 |
| DARR retrieval | A Kumo DARR forecast | How far did the retrieved history pull the forecast away from Kumo direct? | Nothing: the SDK returns no explanation for DARR | `m5_forecasting.ipynb` section 4 |
| Anomaly contributions | One flagged row of a Kumo-Anomaly run | Which channels make up the score that crossed the threshold? | `ADDiffusionConfig(explain=True)` | `mtsbench_anomaly_detection.ipynb` sections 2, 4 and 5 |
| Historical attribution (optional) | The reconstruction at one event | How does the reconstruction change when earlier observations are replaced with verified normal history? | `historical_attribution=HistoricalAttributionRequest(...)` | Not demonstrated |

None of them is causal.
Each describes how one model responded to its input, not what caused the sales or the fault.

### Direct attribution

With `interpretability=True`, `perform_forecasting` runs the loaded model on the last input window and writes an explanation bundle together with the forecast it explains.
It always explains Kumo direct, the model's own forecast.
The notebooks use three parts of the bundle:

- **Lag by horizon.** A weight for each input day on each forecast day.
  `m5_forecasting.ipynb` section 5 ties each row to its calendar date, and section 8 lets you pick the forecast day.
- **Channel by horizon.** Credit for each input on each forecast day, in two views.
  The output-aware view (`channel_output_aware=True`) is in units of the forecast, and the latent view (the default) is a share of the model's internal movement.
  `m5_feature_attribution.ipynb` sections 4 and 5 show each view, section 6 compares the first forecast day with the last, and section 10 lets you compare any two.
- **Integrated gradients** (`integrated_gradients=True`).
  `m5_feature_attribution.ipynb` section 5 shows them, but they explain the model's internal summary, not the forecast.

Read these weights as rough rankings.
The latent shares can saturate, because the SDK applies a softmax, at temperature 1 by default, to sums that grow along the input window.
Inputs that move together share credit arbitrarily.

### DARR retrieval

Kumo DARR blends two forecasts: `DARR = alpha * direct + (1 - alpha) * retrieved`.
The retrieved part is a weighted average of what followed the past windows most similar to the current one, drawn from the memory you pass as `context_df`.
The SDK returns only the blended forecast, with no list of the windows it retrieved and no weights.
Its explanation does not cover DARR either: with `interpretability=True` the SDK explains Kumo direct even when it is given DARR's memory, as `m5_feature_attribution.ipynb` section 2 shows.
So `m5_forecasting.ipynb` section 4 explains DARR by arithmetic instead: it recovers the retrieved average from the two saved forecasts and compares it with the windows in the memory.
With the SDK default `alpha=0.01`, the DARR forecast is 99% retrieval.

### Anomaly contributions

With `ADDiffusionConfig(explain=True)`, Kumo-Anomaly adds `TopContributors`, `ContributionShares`, `ExplanationCoverage` and `ExplanationMethod` to its results, from the reconstruction it already made, with no extra inference.
A row's score is the mean absolute error (MAE) between the scaled input and the model's reconstruction of it, and each channel's share is its part of that error.
`mtsbench_anomaly_detection.ipynb` compares a detected alert, the first alert inside the labeled anomaly, with a false alert from the same run, the last one before the anomaly.
For each one it shows the observed and reconstructed signals, the score, the threshold and the top channels.
Section 5 measures three things that shape the answer on your run:

- **Reconstruction.** If the model reconstructs the channels close to zero, a channel's share mostly reflects its own scaled value (section 5.1).
- **Labeled events.** One labeled anomaly makes the notebook a case study, not a measure of detection skill (section 5.2).
- **Batch scoring.** The SDK scores the test rows as one batch, so the scaling, the padded final window and the threshold all depend on the whole batch (section 5.3).

The notebook does not use `diagnose_reconstruction=True`, which runs four more inference passes to test level-shift, trend-change, transient-spike and variance-burst repairs.

### Historical attribution (optional)

Historical attribution replaces earlier observations with verified normal history and measures how the reconstruction at a fixed event responds.
You request it with `historical_attribution=HistoricalAttributionRequest(resolver=...)`.
The resolver supplies the verified normal history: either an `AlignedNormalReference`, aligned to the input's features, rows and units, or a `NearestNormalWindowRetriever`, which retrieves donor windows from a declared normal-history bank.
It runs the model again, so it cannot run from saved files.
It returns five metrics in `results.attrs["historical_attribution"]`, and with `report_path` set it adds its own pages to the PDF report.
None of the notebooks demonstrates it.
See [Part 2: Historical attribution](../Kumo-Anomaly/README.md#part-2-historical-attribution) in the Kumo-Anomaly README.

## What the notebooks demonstrate

| Capability | Demonstrated | Where |
| --- | --- | --- |
| Lag-by-horizon attribution of a Kumo direct forecast | Yes | `m5_forecasting.ipynb` section 5 |
| Channel-by-horizon attribution, output-aware view | Yes | `m5_feature_attribution.ipynb` section 4 |
| Channel-by-horizon attribution, latent view | Yes | `m5_feature_attribution.ipynb` section 5 |
| Integrated gradients | Shown, but not read as a forecast explanation | `m5_feature_attribution.ipynb` section 5 |
| An explanation of a Kumo DARR forecast | No: the SDK has none, so the notebook recovers the retrieved average by arithmetic | `m5_forecasting.ipynb` section 4 |
| Anomaly contributions (`TopContributors`, `ContributionShares`) | Yes, and recomputed on a CPU | `mtsbench_anomaly_detection.ipynb` sections 2 and 4 |
| SCS adaptive threshold | Yes, and recomputed on a CPU | `mtsbench_anomaly_detection.ipynb` section 2 |
| Reconstruction diagnosis (`diagnose_reconstruction=True`) | No | - |
| Historical attribution | No | - |
| Kumo-Anomaly PDF report (`report_path`) | No | - |

## How to check a notebook against the SDK

Every notebook first checks that its input files are present and consistent, and stops with a message if they are not.
After that, the notebooks check the explanations in two ways.

- **Anomaly contributions and threshold: recomputed.**
  `mtsbench_anomaly_detection.ipynb` section 2 runs three files of the Kumo-Anomaly SDK in this checkout, `sdk/thresholds.py`, `utils/adaptive_threshold.py` and `sdk/explainability.py`, on the saved input and reconstruction, on a CPU and without the model.
  `SCSThresholdStrategy` must reproduce every saved flag, and `explain_reconstruction_anomalies` must reproduce every saved `TopContributors` and `ContributionShares` entry.
  It also checks that the saved input and reconstruction give the saved MAE.
- **Forecast explanations: matched to the forecast.**
  Recomputing them needs the model, so the M5 notebooks check instead that the saved explanation describes the forecast they show.
  `m5_feature_attribution.ipynb` section 2 checks that both explanation bundles return the Kumo direct forecast for the same dates.
  `m5_forecasting.ipynb` section 5 ties each explanation row to a calendar date.

To read the code behind each explanation, start from these functions:

| Explanation | SDK option | Computed in |
| --- | --- | --- |
| Lag by horizon | `interpretability=True` | `lag_horizon_attribution` in [`Kumo-Forecast/interpretability.py`](../Kumo-Forecast/interpretability.py) |
| Channel by horizon, latent view | `interpretability=True` | `compute_per_channel_flow` and `lag_channel_horizon_attribution` in [`Kumo-Forecast/channel_flow.py`](../Kumo-Forecast/channel_flow.py) |
| Channel by horizon, output-aware view | `channel_output_aware=True` | `compute_target_channel_input_jacobian_importance` in [`Kumo-Forecast/interpretability.py`](../Kumo-Forecast/interpretability.py) |
| DARR blend | `context_df` and `alpha` | `knn_forecast` and the `alpha` blend in [`Kumo-Forecast/sdk/forecasting.py`](../Kumo-Forecast/sdk/forecasting.py) |
| Anomaly contributions | `ADDiffusionConfig(explain=True)` | `explain_reconstruction_anomalies` in [`Kumo-Anomaly/sdk/explainability.py`](../Kumo-Anomaly/sdk/explainability.py) |
| SCS threshold | The default threshold | `SCSThresholdStrategy` in [`Kumo-Anomaly/sdk/thresholds.py`](../Kumo-Anomaly/sdk/thresholds.py) |
| Historical attribution | `historical_attribution=...` | `HistoricalAttributionRequest`, `AlignedNormalReference` and `NearestNormalWindowRetriever` in [`Kumo-Anomaly/sdk/historical_attribution.py`](../Kumo-Anomaly/sdk/historical_attribution.py) |

The SDK READMEs describe each option.
For Kumo-Forecast, see [Interpretability](../Kumo-Forecast/README.md#interpretability) and [Context-Enhanced Forecasting (DARR Mode)](../Kumo-Forecast/README.md#context-enhanced-forecasting-darr-mode).
For Kumo-Anomaly, see [Explainability and reporting](../Kumo-Anomaly/README.md#explainability-and-reporting).

## Data terms

Each dataset has its own terms, and the runs and executed notebooks hold values derived from it.
Check the terms before you download or use the data, and share runs and executed notebooks only as the terms allow.

- **M5, in both forecast notebooks.**
  The data are the files of the M5 Forecasting - Accuracy competition on Kaggle, which you download after accepting the competition rules.
- **mTSBench `MSL_T-13`, in the anomaly notebook.**
  The mTSBench dataset card lists CC BY-NC 4.0, which allows non-commercial use only, and BSD 3-Clause for the original MSL data.

Each notebook ends with its own limitations and provenance.
