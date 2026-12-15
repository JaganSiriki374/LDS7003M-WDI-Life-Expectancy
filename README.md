# Estimating life expectancy for countries a model has never seen

LDS7003M group project. We train regression models to estimate life expectancy at birth for a country in a
given year, from other World Bank indicators for the same year. The models are always tested on countries
they did not see in training. This is estimation, not forecasting, and the models don't show cause and effect.

## Data

Source: World Bank, World Development Indicators (WDI), from the API at `https://api.worldbank.org/v2`.

| Item | Value |
|---|---|
| WDI last updated | 11 Nov 2026 |
| Our access date | 14 Dec 2026 (`data/raw/ACCESS_DATE.txt`) |
| Licence | the World Bank lists CC BY 4.0 for all 17 series (checked one by one in notebook 01); some series are republished from WHO, UNAIDS, FAO, UNESCO and the UN |
| Target | `SP.DYN.LE00.IN`, life expectancy at birth, total (years) |
| Years used | 2000 to 2023 |
| Countries | 217 in WDI, 191 after cleaning (151 development, 40 hold-out) |
| Rows | 4,584 country-years |

Predictors: `NY.GDP.PCAP.PP.KD`, `SH.XPD.CHEX.GD.ZS`, `SH.XPD.CHEX.PC.CD`, `SH.IMM.IDPT`, `SH.IMM.MEAS`,
`SH.H2O.BASW.ZS`, `SH.STA.BASS.ZS`, `EG.ELC.ACCS.ZS`, `SP.URB.TOTL.IN.ZS`, `SP.DYN.TFRT.IN`, `SP.POP.GROW`,
`SN.ITK.DEFC.ZS`, `SH.DYN.AIDS.ZS`, `EN.ATM.PM25.MC.M3`, `SE.SEC.ENRR`, plus region and income group.
`SH.MED.PHYS.ZS` (physicians) was downloaded but dropped because 43% of it is missing. Mortality, survival,
death rate and male/female life expectancy are never used, because they give away the target.

Credit: "World Development Indicators, The World Bank, CC BY 4.0."

## Folders

```
notebooks/          01 to 05, run in this order; helpers.py holds the shared settings and functions
data/raw/           WDI downloads, one CSV per indicator, plus metadata and the access date
data/processed/     files that one notebook saves and a later one reads
EVALUATION_PROTOCOL.md   evaluation rules, written before any model was fitted
```

## How to run

Tested with Python 3.12 and 3.14.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_acquire_clean.ipynb 02_eda_features.ipynb \
    03_models_cv.ipynb 04_selection_tuning_checks.ipynb 05_final_eval.ipynb
```

Or open the notebooks with `jupyter lab` and run them one by one, in order. Keep the virtual environment
active, so Jupyter uses the packages from `requirements.txt`. Notebook 04 takes about 6 minutes because of
the grid searches. The others take under a minute each.

The raw data is already in `data/raw/`, so no internet connection is needed. To download a fresh copy, set
`DOWNLOAD = True` in the first code cell of notebook 01. A fresh copy may give slightly different numbers if
the World Bank has updated WDI since our access date.

## Notebooks

| Notebook | What it does |
|---|---|
| `01_acquire_clean` | download and check the data, remove aggregates, set aside 20% of countries, missing-data rules |
| `02_eda_features` | EDA and feature choices, development countries only |
| `03_models_cv` | dummy, persistence, Ridge, SVR and Random Forest with grouped 5-fold CV; COVID flag test |
| `04_selection_tuning_checks` | RFECV, GridSearchCV, model choice, permutation importance, two checks |
| `05_final_eval` | one final test on the 40 hold-out countries, errors by group, applications |

## Main results

| Model | Grouped-CV MAE, tuned (years) | Hold-out MAE (years) |
|---|---|---|
| Dummy (median) | 6.98 (untuned) | 7.10 |
| **Ridge (chosen)** | 2.38 ± 0.32 | **2.86** (95% range 2.34 to 3.41) |
| SVR (RBF) | 2.20 ± 0.25 | 2.69 |
| Random Forest | 2.23 ± 0.27 | 2.59 |

Ridge was chosen in notebook 04 with a rule written in advance: take the simplest model whose CV MAE is within
one fold standard deviation of the best. The hold-out was used once, after that choice. The tuned CV scores
are model-selection results, so they are a little optimistic.

The hold-out score is about the 40 eligible hold-out countries. Four held-out countries (Liechtenstein, Macao,
Sint Maarten, South Sudan) were removed by the data coverage rule in notebook 01, so the score says nothing
about them.
