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

The datasets we used in this project are all publicly available. Below are the links to access them:

-   Anderson et al., *Diabetes Care* (2016). Multinational home use of closed-loop control is safe and effective. https://doi.org/10.2337/dc15-2468 ([Link to data](https://public.jaeb.org/jdrfapp2/stdy/download/465))
-   Broll et al., *PLOS ONE* (2021). Interpreting blood GLUcose data with R package iglu. https://doi.org/10.1371/journal.pone.0248560 (Data is available in *iglu* package)
-   Brown et al., *NEJM* (2019). Six-month randomized, multicenter trial of closed-loop control in type 1 diabetes. https://doi.org/10.1056/NEJMoa1907863 ([Link to data](https://public.jaeb.org/dataset/573))
-   Colás et al., *PLOS ONE* (2019). Detrended Fluctuation Analysis in the prediction of type 2 diabetes mellitus in patients at risk: Model optimization and comparison with other metrics. https://doi.org/10.1371/journal.pone.0225817 ([Link to data](https://doi.org/10.1371/journal.pone.0225817.s001))
- Das et al., *Scientific Data* (2025). CGMacros: a pilot scientific dataset for personalized nutrition and diet monitoring. https://doi.org/10.1038/s41597-025-05851-7 ([Link to data](https://physionet.org/content/cgmacros/1.0.0/))
- Hall et al., *PLOS Biology* (2018). Glucotypes reveal new patterns of glucose dysregulation. https://doi.org/10.1371/journal.pbio.2005143 ([Link to CGM data](https://journals.plos.org/plosbiology/article/file?type=supplementary&id=10.1371/journal.pbio.2005143.s010), [Link to clinical variables](https://journals.plos.org/plosbiology/article/file?type=supplementary&id=10.1371/journal.pbio.2005143.s014))
-   Lynch et al., *Diabetes Technology & Therapeutics* (2022). The insulin-only bionic pancreas pivotal trial extension study: A multi-center single-arm evaluation of the insulin-only configuration of the bionic pancreas in adults and youth with type 1 diabetes. https://doi.org/10.1089/dia.2022.0341 ([Link to data](https://public.jaeb.org/dataset/579))
- Shah et al., *The Journal of Clinical Endocrinology & Metabolism* (2019). Continuous glucose monitoring profiles in healthy nondiabetic participants: A multicenter prospective study. https://doi.org/10.1210/jc.2018-02763 ([Link to data](https://public.jaeb.org/dataset/559))

Please store the data as follows, then use `./Data/preprocessing.R` to do the preprocessing. The processed data will be stored in `./Data/CleanedData/merged_5min.parquet` and `C:/UCLA_FSPH/Glucose_Forecasting/Data/CleanedData/merged_demo.csv`.

```text
RawData/
├── Anderson_2016/
│   ├── Case Report Forms/
│   ├── Data Tables/
│   ├── APP Outpt Pilot CTR Protocol.pdf
│   └── ReadMe.rtf
├── Brown_2019/
│   ├── Case Report Forms/
│   ├── Data Files/
│   ├── Participant Questionnaires/
│   ├── DCLP3_Clinical_Protocol_Pivotal_Study_v10.0_5_NOV_2018.pdf
│   └── ReadMe.rtf
├── CGMacros_2025/
│   ├── CGMacros-001/
│   ├── ...
│   ├── CGMacros-049/
│   ├── bio.xlsx
│   ├── gut_health_test.xlsx
│   └── microbes.xlsx
├── Colas_2019/
│   └── S1/
├── Hall_2018/
│   ├── pbio.2005143.s010
│   └── pbio.2005143.s014
├── Lynch_2022/
│   ├── CRFs/
│   ├── Data Tables/
│   ├── Data Tables in SAS/
│   ├── DataGlossary.rtf
│   ├── IOBP_PIVOTAL_PROTOCOL_V8.5_26JAN2021.pdf
│   └── IOBP2 Dataset ReadMe.rtf
└── Shah_2019/
    ├── NonDiabBaselineComp.xlsx
    ├── NonDiabDeviceBGM.xlsx
    ├── NonDiabDeviceCGM.xlsx
    ├── NonDiabDeviceIssue.xlsx
    ├── NonDiabDiabTannerStaging.xlsx
    ├── NonDiabFollowUpComp.xlsx
    ├── NonDiabMedication.xlsx
    ├── NonDiabParticipantLogs.xlsx
    ├── NonDiabPreExistingCondition.xlsx
    ├── NonDiabPtFinalStatus.xlsx
    ├── NonDiabPtRoster.xlsx
    ├── NonDiabSampleResults.xlsx
    ├── NonDiabScreening.xlsx
    ├── NonDiabVisitInfo.xlsx
    ├── ReadMe.rtf
    └── T1DX CRFs.pdf

```



### CGMacros Data for Multimodal Experiment

```bash
conda activate cgm-fusion
python ./Data/CGMacros_preprocessing.py
```

### CGMacros Multimodal Data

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

#### Data Layout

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

#### Quick Start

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

#### Outputs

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