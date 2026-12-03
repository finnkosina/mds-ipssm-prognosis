# IPSS-M prognosis after two-year survival

**Finn Kosina and David Liang**

Code accompanying our DATA 146 / CPH 100 final project, UC Berkeley, Fall 2026.

**Question:** Among patients with myelodysplastic neoplasms (MDS) who survive two years, how much next-year mortality information remains in their original IPSS-M assessment, and can available baseline predictors add to it?

This matters when using a baseline assessment to counsel patients later in follow-up. We examine category-specific mortality, prediction at baseline versus year two, and added information from baseline factors. The primary cohort includes **2,190 patients at baseline, 1,016 at month 24, across 23 centres**. Outcomes cover months **0–12** and **24–36**.

The high/very-high mortality gap narrows (24%/48% to 34%/36%). Category AUC falls from 0.769 to 0.683, while broader prognostic information persists. Adding age improves year-two Brier score from 0.1218 to 0.1186; other tested additions do not establish further benefit.

## Run

From the repository root, use an activated Python 3.12 virtual environment (tested with 3.12.14):

```bash
python -m pip install -e . -c requirements-reproduce.txt
python -m mds_landmark figures
python -m unittest discover -s tests -v
```

Figures rebuild from `results/reference.json` without patient data. For a full rerun, obtain:

| Files | Source |
|---|---|
| Training ZIP and outcome CSV | [Challenge 162, QRT / Institut Gustave Roussy](https://challengedata.ens.fr/challenges/162) |
| `data_clinical_patient.txt`, `data_clinical_sample.txt` | [cBioPortal IWG release](https://github.com/cBioPortal/datahub/tree/master/public/mds_iwg_2022) |

Follow the providers' terms. Put files in the ignored `data/` directory or pass other paths. The ZIP must contain `X_train/clinical_train.csv` and `X_train/molecular_train.csv`; outcomes require `ID`, `OS_YEARS`, `OS_STATUS`.

```bash
python -m mds_landmark run --challenge-zip data/X_train.zip --targets data/Y_train.csv --patients data/data_clinical_patient.txt --samples data/data_clinical_sample.txt --output results/run
python -m mds_landmark verify
```

Each run writes `results.json` and four PNG/PDF figures into a new directory. `verify` checks all 19 retained result tables and cohort counts, including intervals, at tolerance `1e-8`. Input hashes and software versions are recorded. No patient records, individual predictions or fitted models are exported.

Validation: a full source-data rerun reproduced all 19 reference tables and cohort counts; eight automated tests passed. Tests use synthetic data and do not require patient files.

## Code

| Module | Purpose |
|---|---|
| `data.py` | Source validation, linkage and baseline inputs |
| `models.py` | Predictor blocks, estimators, censoring weights and metrics |
| `analysis.py` | Mortality, prediction and shared feature-comparison engine |
| `figures.py` | Four manuscript figures |
| `__main__.py` | Run and verification commands |

## Methods

- **Cohorts:** 3,323 records → 3,120 usable outcomes → 2,518 complete scores → 2,190 WHO 2016 MDS cases. The broader cohort is a sensitivity analysis. Time zero follows IWG sampling metadata; source linkage and outcome agreement are checked.
- **Mortality:** Kaplan–Meier `1 − S(t+12)/S(t)`. Eligibility requires observed follow-up beyond the landmark. Category contrasts use 1,000 patient bootstrap draws, stratified by category and paired across landmarks (seed 20261202).
- **Prediction:** five fixed centre folds; training-only preprocessing and censoring estimation. Logistic regression uses median imputation, missingness indicators, standardization and `C=0.05`. Boosting uses 110 iterations, learning rate 0.05, five leaves, minimum leaf size 45, L2=3, seed 52. Cox uses ridge=25. Settings are fixed and exploratory.
- **Evaluation:** IPCW AUC, Brier score and quintile calibration. Brier divides weighted squared error by eligible N. Population Kaplan–Meier risk is the naive baseline. Performance intervals use 1,000 paired centre-bootstrap draws (seed 20261201), holding predictions and weights fixed.
- **Features:** 17 predictor blocks × two architectures; six focused outside-score configurations. Raw inputs exclude calculated scores but partially overlap their components. Age, WBC, ANC, monocytes and TET2 are outside IPSS-M; sex and disease origin are also tested. Age is compared with score alone, later additions with score plus age. Simultaneous intervals cover 120 block contrasts or 40 focused contrasts; temporal contrasts form separate families.

`mds_*` results are primary; `broader_*` are sensitivity results. Positive `gain` favours the candidate; `lo/hi` are pointwise intervals and `sim_lo/sim_hi` simultaneous intervals. Exact features are in `models.py`. The original scores are read from the clinical release; mutation indicators do not reconstruct the full IPSS-M specification.

**Limits:** score-development overlap, survivor selection, incomplete molecular encoding and absent treatment/serial measurements. Centre-held-out fitting is not independent validation of IPSS-M. Bootstrap intervals omit model-development uncertainty. Similar category estimates do not prove equivalent risk; age's contribution at year two does not establish that it increases over time. No clinical decision policy is inferred.

## Attribution

AI assisted coding and analysis. Data, scores and software retain their providers' terms. Citation metadata: [CITATION.cff](CITATION.cff).

- **Scores:** [Greenberg et al., IPSS-R (2012)](https://doi.org/10.1182/blood-2012-03-420489); [Bernard et al., IPSS-M (2022)](https://doi.org/10.1056/EVIDoa2200008). The [authors' input specification](https://github.com/papaemmelab/ipssm-api) informed the feature audit; its code is not bundled.
- **Clinical context:** [Pfeilstöcker et al. (2016)](https://doi.org/10.1182/blood-2016-02-700054), temporal MDS risk; [Bobak et al. (2025)](https://doi.org/10.1200/CCI-25-00236), longitudinal prediction; [Creignou et al. (2024)](https://doi.org/10.1111/joim.13790), transfusion information.
- **Methods:** [van Houwelingen (2007)](https://doi.org/10.1111/j.1467-9469.2006.00529.x), landmarking; [Uno et al. (2007)](https://doi.org/10.1198/016214507000000149), discrimination; [Graf et al. (1999)](https://pubmed.ncbi.nlm.nih.gov/10474158/), Brier evaluation.
- **Software:** [scikit-learn](https://jmlr.org/papers/v12/pedregosa11a.html), [scikit-survival](https://jmlr.org/papers/v21/20-729.html), NumPy, pandas, SciPy, Matplotlib, threadpoolctl and joblib.
