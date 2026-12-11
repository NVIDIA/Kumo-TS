# Kumo-TS

Kumo-TS (formerly NV-Tesseract) is an open-source time series analysis library covering forecasting and anomaly detection. The forecasting module builds on a pretrained transformer backbone; anomaly detection uses diffusion-based models powered by NVIDIA's proprietary algorithms.

## Overview

- **Kumo-Forecast**: DataFrame-first API for multivariate time series forecasting with DARR (context-enhanced) mode, built on a vendored backbone.
- **Kumo-Anomaly**: Diffusion-based multivariate anomaly detection using novel proprietary algorithms.

## Getting Started

### Installation

Clone the repo and install the desired package. Each package has its own environment and lockfile:

#### Kumo-Forecast
```bash
git clone https://github.com/NVIDIA/Kumo-TS.git
cd Kumo-TS/Kumo-Forecast
uv sync --frozen --python 3.12   # or: pip install -e .
```

#### Kumo-Anomaly
```bash
git clone https://github.com/NVIDIA/Kumo-TS.git
cd Kumo-TS/Kumo-Anomaly
uv sync --frozen --python 3.12   # or: pip install -e .
```

Run each example from its package directory using `uv run python`, or activate that package’s `.venv`. Install the packages in separate environments because both expose a top-level `sdk` module.

### Quick Start

#### Kumo-Forecast
```python
from sdk.forecasting import ForecastingConfig, perform_forecasting
import pandas as pd
import numpy as np

df = pd.DataFrame({
    "timestamp": pd.date_range("2023-01-01", periods=600, freq="h"),
    "target": np.sin(np.linspace(0, 4 * np.pi, 600)),
    "feature_a": np.random.randn(600),
})

config = ForecastingConfig(
    seq_len=512,
    forecast_horizon=72,
)
forecasts = perform_forecasting(df=df, config=config)
# Returns a DataFrame with `target_forecast` column containing 72 predictions
```

Forecasting options can also be moved into a YAML file and passed as the typed
configuration source — a fully commented template is packaged at
`Kumo-Forecast/sdk/forecasting_inference_config.yaml`:

```python
from sdk.forecasting import perform_forecasting

results = perform_forecasting(
    df=df,
    config="sdk/forecasting_inference_config.yaml",
)
```

#### DARR (Context-Enhanced) Forecasting

```python
darr_config = ForecastingConfig(
    seq_len=512,
    forecast_horizon=72,
    alpha=0.2,   # 20% direct, 80% kNN
    k=64,
    temperature=0.05,
)
darr_result = perform_forecasting(
    df=df,
    config=darr_config,
    context_df=historical_df,  # Historical data for kNN retrieval
)
```

#### Interpretability

Forecasting includes a model-agnostic **interpretability** framework that explains *why* a forecast looks the way it does — without modifying the underlying model. Pass `interpretability=True` to write an explanation bundle alongside the forecast: lag and feature attributions per horizon, semantic-flow diagnostics, trajectory stability, and optional embedding Integrated Gradients (JSON, CSVs, and PDF report):

```python
interp_config = ForecastingConfig(
    seq_len=512,
    forecast_horizon=72,
    interpretability=True,
    interpretability_output=None,  # "json", "pdf", or None for both
    interpretability_out_dir="interpretability_output",
)
results = perform_forecasting(df=df, config=interp_config)
# Bundle written under interpretability_output/run_<UTC-timestamp>/
```

See [`Kumo-Forecast/README.md`](Kumo-Forecast/README.md#interpretability) for the full interpretability reference and artifact catalogue.

#### Kumo-Anomaly
```python
from sdk.anomaly_analysis import perform_anomaly_analysis_with_diffusion
import pandas as pd

df = pd.read_csv("your_timeseries_data.csv")

results = perform_anomaly_analysis_with_diffusion(
    df=df,
    threshold_strategy="scs",  # or "macs"
    nsample=15,
)
# Returns DataFrame with anomaly scores and binary anomaly flags
```

## Requirements

- Python 3.12+ for the installation commands above (Kumo-Forecast declares Python 3.10+; Kumo-Anomaly requires Python 3.12+)
- PyTorch 2.7+
- pandas, numpy
- Pretrained model weights (auto-downloaded from [Kumo-Forecast](https://huggingface.co/nvidia/Kumo-Forecast) or [Kumo-Anomaly](https://huggingface.co/nvidia/Kumo-Anomaly) on Hugging Face)
- GPU recommended (CUDA or Apple MPS); falls back to CPU automatically

Exact runtime requirements are declared in each package’s `pyproject.toml`; `uv.lock` records resolved versions for reproducible installation. See [third-party dependencies](THIRD_PARTY_LICENSES.md#runtime-dependencies-pypi) for the dependency inventory.

## Usage

### Kumo-Forecast
- See [`Kumo-Forecast/README.md`](Kumo-Forecast/README.md) for full API reference and examples
- Run [`Kumo-Forecast/sdk/quick_example.py`](Kumo-Forecast/sdk/quick_example.py) for an end-to-end example
- Fine-tune on your own CSV with [`Kumo-Forecast/examples/finetune_example.py`](Kumo-Forecast/examples/finetune_example.py)

### Kumo-Anomaly
- See [`Kumo-Anomaly/README.md`](Kumo-Anomaly/README.md) for detailed usage and configuration
- Run [`Kumo-Anomaly/examples/quick_example.py`](Kumo-Anomaly/examples/quick_example.py) for an end-to-end example with synthetic or custom datasets
- Fine-tune on normal windows from your own CSV with [`Kumo-Anomaly/examples/finetune_example.py`](Kumo-Anomaly/examples/finetune_example.py)

## Examples

Three notebooks show what the models can explain.
They need a saved run that you make yourself with the SDK, its pretrained checkpoint and the dataset, preferably on a CUDA GPU: the repository ships no run, no outputs and no script that makes one.
With a run saved, each notebook computes its results on a CPU, with no GPU or model download.

- [`Kumo-Forecast/examples/m5_forecasting.ipynb`](Kumo-Forecast/examples/m5_forecasting.ipynb) reads a Kumo-Forecast run on daily unit sales for one Walmart item in one store, scores Kumo direct and Kumo DARR against a weekly baseline, and shows which earlier dates mattered most for a forecast day you pick.
- [`Kumo-Forecast/examples/m5_feature_attribution.ipynb`](Kumo-Forecast/examples/m5_feature_attribution.ipynb) explains the Kumo direct forecast from the same run by input: how much past sales, price, SNAP benefit days and calendar events each influenced it, from the first forecast day to the last.
- [`Kumo-Anomaly/examples/mtsbench_anomaly_detection.ipynb`](Kumo-Anomaly/examples/mtsbench_anomaly_detection.ipynb) reads a Kumo-Anomaly run on NASA Mars Science Laboratory telemetry and compares an alert on the labeled anomaly with a false alert, showing the signals, the anomaly score, the threshold and the channels that contributed most.

Not sure which one to open? [`docs/explainability.md`](docs/explainability.md) matches each question to a notebook, explains each kind of explanation, and shows how to check it against the SDK.
For the two M5 notebooks, "Input files: the run folder" in `m5_forecasting.ipynb` gives the files the run must hold, where the data and the model come from, and the SDK steps that make each file; for the anomaly notebook, its "Before you run it" section does.
The "Before you run it" sections of `m5_forecasting.ipynb` and the anomaly notebook give the commands that create each CPU kernel.

## Capabilities

| Module | Status | Description |
|--------|--------|-------------|
| `Kumo-Forecast/` | ✅ Available | Time series forecasting with DARR (context-enhanced) mode |
| `Kumo-Anomaly/` | ✅ Available | Diffusion-based multivariate anomaly detection with adaptive thresholding |

## Repository Structure

```
Kumo-TS/
├── .github/
│   └── workflows/
│       └── ci.yml               # CI pipeline
├── scripts/
│   └── add_spdx_headers.py     # SPDX license header tooling
├── third_party/                 # Upstream LICENSE files for vendored/in-tree third-party code
│   ├── README.md
│   └── dpm-solver/
├── Kumo-Forecast/                 # Time series forecasting
│   ├── pyproject.toml           # Project configuration
│   ├── README.md                # Forecasting documentation
│   ├── backbone.py              # Vendored transformer backbone
│   ├── model.py                 # Model construction utilities
│   ├── dataset_longhorizon.py   # Dataset classes for long-horizon forecasting
│   ├── interpretability.py      # Model-agnostic forecast explanation engine
│   ├── channel_flow.py          # Batched feature-axis Jacobian attribution
│   ├── integrated_gradients.py  # Embedding Integrated Gradients
│   ├── examples/
│   │   ├── finetune_example.py  # CSV fine-tuning example
│   │   ├── m5_forecasting.ipynb           # Forecast accuracy and the earlier dates that mattered, from a saved run
│   │   ├── m5_feature_attribution.ipynb   # Which inputs mattered for the same forecast
│   │   ├── requirements-forecast-cpu.in   # CPU kernel pins for both M5 notebooks
│   │   ├── requirements-forecast-cpu.txt  # Hash-pinned lock generated from the .in file
│   │   └── tests/               # Fine-tuning example tests
│   └── sdk/
│       ├── forecasting.py       # Core perform_forecasting() implementation
│       ├── quick_example.py     # End-to-end usage example
│       ├── README.md            # SDK parameter and artifact reference
│       └── tests/               # Test suite and sample datasets
├── Kumo-Anomaly/                # Multivariate anomaly detection
│   ├── pyproject.toml           # Project configuration
│   ├── README.md                # Kumo-Anomaly documentation
│   ├── sdk/                     # Main inference functions
│   │   ├── anomaly_analysis.py  # Main API function
│   │   ├── inference_ad.py      # Core diffusion inference
│   │   ├── inference_worker.py  # Multi-GPU worker
│   │   ├── thresholds.py        # SCS/MACS adaptive thresholding
│   │   └── tests/               # SDK tests
│   ├── models/                  # Diffusion model implementations
│   │   ├── main_model.py
│   │   ├── diff_models.py
│   │   └── utils.py
│   ├── utils/                   # Preprocessing and utilities
│   │   ├── tsb_ad_preprocessor.py
│   │   ├── adaptive_threshold.py
│   │   ├── json_utils.py
│   │   └── dpm_solver_pytorch.py
│   └── examples/                # Usage examples and datasets
│       ├── quick_example.py     # Complete example (synthetic + custom data)
│       ├── finetune_example.py  # CSV fine-tuning example
│       ├── mtsbench_anomaly_detection.ipynb  # Explains an alert from a saved run
│       ├── requirements-anomaly-cpu.in       # CPU kernel pins for that notebook
│       ├── requirements-anomaly-cpu.txt      # Hash-pinned lock generated from the .in file
│       ├── datasets/            # Sample datasets and documentation
│       └── tests/               # Example tests
├── docs/
│   └── explainability.md        # Which example notebook answers which question
└── Makefile                     # Linting and formatting commands
```

## Contribution Guidelines

- Start here: [`CONTRIBUTING.md`](CONTRIBUTING.md) — includes Developer Certificate of Origin (`Signed-off-by`) and IP-review expectations for NVIDIA contributors.
- Code of Conduct: [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md)

## Security

- Vulnerability disclosure: `SECURITY.md`
- Do not file public issues for security reports.

## Support

- How to get help: [GitHub Issues](https://github.com/NVIDIA/Kumo-TS/issues)

## License

This project is licensed under the Apache License, Version 2.0 — see [`LICENSE`](LICENSE). Third-party attribution required on distribution is summarized in [`NOTICE`](NOTICE); dependency summaries are in [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

## Blogs

- [NVIDIA Kumo Forecast Combines Pretrained Time-Series Representations with Historical Pattern Retrieval and Interpretability](https://huggingface.co/blog/nvidia/kumo-forecast) — Hugging Face, October 21, 2026.
- [NVIDIA Kumo Anomaly Brings Diffusion-Based Anomaly Detection to Multivariate Time Series](https://huggingface.co/blog/nvidia/kumo-anomaly) — Hugging Face, October 21, 2026.
- [New NVIDIA NV-Tesseract Time Series Models Advance Dataset Processing and Anomaly Detection](https://developer.nvidia.com/blog/new-nvidia-nv-tesseract-time-series-models-advance-dataset-processing-and-anomaly-detection/)
- [Smarter Anomaly Detection in Semiconductor Manufacturing with NV-Tesseract and NVIDIA Inference Microservices](https://developer.nvidia.com/blog/smarter-anomaly-detection-in-semiconductor-manufacturing-with-nvidia-nv-tesseract-and-nvidia-nim/)
- [NV-Tesseract-AD: Diffusion-Based Anomaly Detection with Curriculum Learning Across Industries](https://developer.nvidia.com/blog/advancing-anomaly-detection-for-industry-applications-with-nvidia-nv-tesseract-ad/)

## References

- A. Gautam, M. Ravikiran, S. Qureshi, S. F. Ekiz, C. Jagwani, M. Elhadidy, S. Roka. "[NV-Tesseract-AD: Curriculum-Enhanced Conditional Diffusion for Multivariate Time-Series Anomaly Detection](https://arxiv.org/abs/2610.12754)." *arXiv preprint arXiv:2610.12754*, 2026.
- M. A. Li, M. Ravikiran, A. Gautam. "[NVExplain: Explaining Time Series Forecasting with Latent Trajectory Analysis and Structure-Preserving Surrogates](https://arxiv.org/abs/2608.25080)." *arXiv preprint arXiv:2608.25080*, 2026.
- M. Ravikiran, A. Gautam, A. Chulani. "Beyond MAE: Measuring Forecast Reliability with Temporal Dependence-Aware Error (TDE)." *2025 IEEE International Conference on Big Data (BigData)*, pp. 7271–7277, 2025.
- A. Gautam, M. Ravikiran, F. S. Ekiz. "Memory-Augmented Forecasting: Scalability and Generalization Across Temporal Domains." *2025 IEEE International Conference on Big Data (BigData)*, pp. 7258–7265, 2025.
- M. A. Li, A. Gautam. "Segmented Confidence Sequences and Multi-Scale Adaptive Confidence Segments for Anomaly Detection in Nonstationary Time Series." *Proceedings of the 2025 5th International Conference on Artificial Intelligence and Application Technologies*, pp. 6–15, 2025.
