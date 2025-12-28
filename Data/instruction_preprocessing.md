# Instruction on Preprocessing Data

This document outlines the steps for preprocessing data. The datasets we used in this project are all publicly available. Below are the links to access them:

-   Anderson et al., *Diabetes Care* (2016). Multinational home use of closed-loop control is safe and effective. https://doi.org/10.2337/dc15-2468 ([Link to data](https://public.jaeb.org/jdrfapp2/stdy/download/465))
-   Broll et al., *PLOS ONE* (2021). Interpreting blood GLUcose data with R package iglu. https://doi.org/10.1371/journal.pone.0248560 (Data is available in *iglu* package)
-   Brown et al., *NEJM* (2019). Six-month randomized, multicenter trial of closed-loop control in type 1 diabetes. https://doi.org/10.1056/NEJMoa1907863 ([Link to data](https://public.jaeb.org/dataset/573))
-   Colás et al., *PLOS ONE* (2019). Detrended Fluctuation Analysis in the prediction of type 2 diabetes mellitus in patients at risk: Model optimization and comparison with other metrics. https://doi.org/10.1371/journal.pone.0225817 ([Link to data](https://doi.org/10.1371/journal.pone.0225817.s001))
- Das et al., *Scientific Data* (2025). CGMacros: a pilot scientific dataset for personalized nutrition and diet monitoring. https://doi.org/10.1038/s41597-025-05851-7 ([Link to data](https://physionet.org/content/cgmacros/1.0.0/))
- Hall et al., *PLOS Biology* (2018). Glucotypes reveal new patterns of glucose dysregulation. https://doi.org/10.1371/journal.pbio.2005143 ([Link to CGM data](https://journals.plos.org/plosbiology/article/file?type=supplementary&id=10.1371/journal.pbio.2005143.s010), [Link to clinical variables](https://journals.plos.org/plosbiology/article/file?type=supplementary&id=10.1371/journal.pbio.2005143.s014))
-   Lynch et al., *Diabetes Technology & Therapeutics* (2022). The insulin-only bionic pancreas pivotal trial extension study: A multi-center single-arm evaluation of the insulin-only configuration of the bionic pancreas in adults and youth with type 1 diabetes. https://doi.org/10.1089/dia.2022.0341 ([Link to data](https://public.jaeb.org/dataset/579))
- Shah et al., *The Journal of Clinical Endocrinology & Metabolism* (2019). Continuous glucose monitoring profiles in healthy nondiabetic participants: A multicenter prospective study. https://doi.org/10.1210/jc.2018-02763 ([Link to data](https://public.jaeb.org/dataset/559))

Please store the data as follows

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

CGM data were preprocessed following a standardized pipeline. Eligible participants were restricted to adults (age $\geq$ 18 years). For T1D cohorts, as the underlying studies were designed around closed-loop insulin delivery systems, we restricted the analysis to CGM observations collected prior to randomization, including periods with non–closed-loop insulin pump use or no insulin pump use, thereby excluding all closed-loop control data. CGM data recorded on dates with documented adverse events were excluded. Implausible glucose values ($<$ 40 mg/dL or $>$ 400 mg/dL) were truncated to 40 and 400 mg/dL, respectively. To mitigate sensor initialization effects, the first 2 hours of each CGM segment were discarded. Missing CGM values were linearly interpolated when gaps were $\leq$ 2 hours, and continuous segments shorter than 26 hours were excluded. For model evaluation, data were split using an out-of-distribution scheme with 20% of participants held out, while the remaining data were randomly divided into training, validation, and test sets at a 50% / 25% / 25% ratio.

For multimodality section, similar data cleaning pipeline was applied. Food image records, when available, were aligned with CGM data by retaining only photographs depicting the food items themselves, excluding post-meal or empty-plate images, and timestamps were rounded to the nearest 5 minutes. CGM glucose values were resampled to a uniform 5-minute resolution and rounded to integers; short missing intervals were linearly interpolated, while subjects exhibiting extended recording gaps were segmented into independent temporal sequences to avoid interpolation across long discontinuities. All time series were ordered chronologically and split into training, validation, and test sets using a 6:2:2 ratio to prevent information leakage.

"./Data/CleanedData" will store the processed data of 8 public available datasets. "./Data/CGMacros_clean" will store the processed data of CGMacros dataset for multimodality section.