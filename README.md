# Cassava Early Disease Detection

AI-based early detection of cassava diseases using spectral data and images,
with preprocessing, feature extraction, and machine learning for disease classification.

---

> **⚠️ Dataset Notice**
> The raw dataset is **large** and is stored **locally outside this repository**.
> It is **not** — and must **never** be — committed to Git.
> See `data/` below for the expected directory layout.

---

## Repository Structure

```
cassava-early-disease-detection/
├── data/                   # Local data directories (Git-ignored)
│   ├── raw/                # Original, immutable dataset files — stored outside Git
│   ├── processed/          # Cleaned / pre-processed data
│   └── features/           # Extracted feature files ready for modelling
│
├── notebooks/              # Exploratory & experimental Jupyter notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   └── 03_feature_extraction.ipynb
│
├── src/                    # Production-quality Python source code
│   ├── preprocessing/      # Data cleaning and preprocessing pipelines
│   │   ├── __init__.py
│   │   └── preprocess.py
│   ├── features/           # Feature engineering and extraction logic
│   │   ├── __init__.py
│   │   └── extract_features.py
│   └── utils/              # Shared helper utilities
│       ├── __init__.py
│       └── helpers.py
│
├── configs/
│   └── config.yaml         # Centralised project configuration (paths, hyperparams, etc.)
│
├── outputs/                # Generated artefacts (Git-ignored by default)
│   ├── figures/            # Plots and visualisations
│   └── reports/            # Summary reports
│
├── requirements.txt        # Python dependencies
├── .gitignore              # Files and directories excluded from version control
└── README.md               # This file
```

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-org>/cassava-early-disease-detection.git
cd cassava-early-disease-detection
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Point to your local dataset

Edit `configs/config.yaml` and set the `data.raw_dir` path to wherever the
dataset lives on your machine.

---

## Directory Details

| Directory | Purpose |
|-----------|---------|
| `data/raw/` | Immutable source data — **never modify, never commit** |
| `data/processed/` | Outputs of preprocessing scripts |
| `data/features/` | Extracted feature matrices / tensors |
| `notebooks/` | Jupyter notebooks for exploration and prototyping |
| `src/preprocessing/` | Reusable preprocessing code |
| `src/features/` | Feature extraction pipelines |
| `src/utils/` | Shared utilities (logging, I/O helpers, etc.) |
| `configs/` | YAML configuration files |
| `outputs/figures/` | Saved plots (auto-generated, Git-ignored) |
| `outputs/reports/` | Experiment reports (auto-generated, Git-ignored) |

---

## Contributing

1. Create a feature branch: `git checkout -b feature/<name>`
2. Commit your changes with clear messages.
3. Open a pull request against `main`.

---

## License

_To be decided._
