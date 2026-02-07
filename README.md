# CGM_Forecasting

## Environment Setup

We recommend using Conda to create the base environment and pip to install
project-specific dependencies.

### Step 1: Create Conda environment

```bash
conda env create -f environment.yml
conda activate cgm-fusion
```

### Step 2: Install Python packages via pip

```bash
pip install -r requirements.txt
```

Some experiments use the TimesFM model. Please follow the official installation instructions provided by the authors:

https://github.com/google-research/timesfm

## Data Cleaning

### Model Comparison Data

### CGMacros Data for Multimodal Experiment

```bash
conda activate cgm-fusion
python ./Data/CGMacros_preprocessing.py
```

## CGMacros Analysis Data Pipeline

This repository contains a script `CGMacros_GetAnalysisData.py`, which is a **fully reproducible, end-to-end data preparation pipeline** for the CGMacros multimodal glucose forecasting experiments.

The script performs (in order):

1. **Download checkpoints** from Hugging Face (ConvNeXT finetuned on Food101 + Chronos checkpoint).
2. **Compute image embeddings** for CGMacros meal photos:
   - Category-supervised ConvNeXT embedding
   - Nutrition-aligned ConvNeXT embedding
3. **Optional UMAP reduction** on image embeddings (1024 → 8 dims, in-place CSV update).
4. **Build wide analysis datasets** (train/val + test) with sliding windows, and merge modalities.
5. **Extract Chronos-Bolt embeddings** from CGM context windows and write final parquet files.

---

### Data Layout

`--cleaned-folder` should point to the root folder containing subject subfolders:

```text
CGMacros_clean/
├── CGMacros-001/
│   ├── photos/
│   │   ├── *.jpg
│   │   ├── *.png
│   │   └── *.jpeg
│   └── CGMacros-001_images_only.csv
│
├── CGMacros-002/
│   ├── photos/
│   │   └── *.jpg
│   └── CGMacros-002_images_only.csv
│
├── ...
│
├── CGMacros-049/
│   ├── photos/
│   │   └── *.jpg
│   └── CGMacros-049_images_only.csv
│
├── CGMacros_gl_hr_5min_long.csv
└── bio.csv
```

-   `photos/` contains meal images aligned to CGM timestamps.
-   `{CGMacros-XXX}_images_only.csv` contains per-image metadata, including meal type and macronutrients.
-   `CGMacros_gl_hr_5min_long.csv` contains the full longitudinal CGM time series with train/val/test split labels.
-   `bio.csv` contains subject-level demographic and clinical variables.

### Quick Start

```bash
# Run with defaults
python ./Data/CGMacros_GetAnalysisData.py
```

```bash
# Override paths
python ./Data/CGMacros_GetAnalysisData.py \
  --cleaned-folder /path/to/CGMacros_clean \
  --output-folder  /path/to/output \
  --classes-txt    /path/to/classes.txt
```

### Outputs

All outputs are written to --output-folder:

-   Image feature CSVs

    -   Category_supervised.csv

    -   Nutrition_aligned.csv


-   Multimodal datasets

    -   CategoryLabel_dataset_train.parquet

    -   CategoryLabel_dataset_test.parquet

    -   NutritionAligned_dataset_train.parquet

    -   NutritionAligned_dataset_test.parquet

-   Logs

    -   CGMacros_GetAnalysisData.log