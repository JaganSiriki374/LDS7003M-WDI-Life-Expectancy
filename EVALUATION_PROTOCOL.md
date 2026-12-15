# Evaluation rules (fixed before any model is fitted)

Written on 14 Dec 2026, after notebook 02 (EDA) and before notebook 03 (first model fit).
We don't change these rules after seeing results. If we have to change one, we write the change and the
reason at the bottom of this file, with the date.

## Data used for each step

* **Development set:** the 151 training countries (3,624 rows, 2000 to 2023). All EDA, feature choices,
  model comparison, feature selection, tuning, and both checks in section 4 use only these countries.
* **Final hold-out:** 40 countries (960 rows). We use them once, in notebook 05, after the model is chosen.

## Who the final score is about

At the start 44 countries were held out. 4 of them were removed by the coverage rule from notebook 01
(more than 30% of predictor values missing): Liechtenstein, Macao, Sint Maarten and South Sudan. So the
final hold-out score is about the **40 eligible countries**, not about every country in the world. When we
talk about countries with sparse data we say that these 4 were excluded, and that South Sudan is a
low-income conflict country, the type of place where estimates are hardest. The 22 training countries
removed by the same rule are mostly small territories. The model is not meant for any of these places.

## Cross-validation

* `GroupKFold`, 5 folds, grouped by country, `shuffle=True`, `random_state=42` (`notebooks/helpers.py`).
  Each country is in one fold only.
* The same splitter is used for model comparison, RFECV and GridSearchCV.
* Imputation (median, with missing flags), scaling and one-hot encoding are fitted inside each fold
  through sklearn pipelines.

## Metrics and model choice

* **Main metric:** grouped-CV MAE in years. Lower is better.
* Also reported: RMSE in years and R². All as mean ± standard deviation over the 5 folds.
* The final choice uses the **tuned** models (notebook 04), with the rule below. Notebook 03 compares
  untuned models only to understand them, not to choose.
* **Choice rule (one-fold-standard-deviation rule):** this uses the standard deviation of the 5 fold
  MAEs, not a standard error. It is a rough measure of how much the score moves between folds.
  1. Find the tuned model with the lowest mean grouped-CV MAE. Call it the best model.
  2. Cutoff = best model's mean CV MAE + the standard deviation of **the best model's own** 5 fold MAEs.
  3. From all tuned models with mean CV MAE at or below the cutoff, choose the simplest. Simplest first:
     Ridge, then SVR, then Random Forest.
  4. Report the best model, the cutoff, and the chosen model, even when they are the same.
* **COVID flag:** notebook 03 runs Ridge, SVR and Random Forest with and without `covid_period`. The flag
  stays in the feature set only if it lowers mean CV MAE for at least 2 of the 3 models. Otherwise it is
  removed before notebook 04.
* The hold-out score is never used to choose or change a model.

## Feature selection and tuning (notebook 04)

Written before notebook 04 was run.

* **Like-for-like start:** the untuned models are run again with the feature set saved by notebook 03
  (no COVID flag) on the same folds. All "before vs after" numbers use these as "before".
* **RFECV with Ridge, by variable:** a variable is removed together with its one-hot columns and its
  missing flag. In each of the 5 grouped folds, Ridge is fitted on the training part, the variable with
  the smallest largest absolute standardised coefficient is removed, and this repeats down to 1 variable.
  Each size is scored on the fold's test countries.
* **Number of variables:** the smallest number whose mean MAE is at or below the best mean MAE + the
  standard deviation of the best size's fold MAEs (same idea as the model choice rule). Then the same
  elimination is run on all development countries to get the variables.
* **Feature set per model:** each model goes into tuning with the feature set (all or RFECV) that gives it
  the lower untuned grouped-CV MAE.
* **Tuning:** `GridSearchCV` on the same grouped folds, refit on MAE. If a best value sits at the edge of
  its grid, we say so.
* **Permutation importance:** for the chosen model, computed on the test part of each grouped fold
  (model fitted on the other folds), 10 repeats, MAE. Raw variables are permuted, so region and income
  group are permuted as whole variables, never single one-hot columns.

## Baselines

* **Dummy:** always predicts the training median. Scored on all rows.
* **Persistence:** predicts last year's life expectancy for the same country. It can only be scored on
  rows where the previous year exists (2001 to 2023 for every country, so 23 of the 24 years). The main
  model is scored **on the same rows** for this comparison, and we report the row count.
  Persistence needs last year's target, so it isn't a fair rival for a model that never sees the
  target. It shows how much harder our task is than simple year-to-year copying.

## Checks (development countries only)

1. **Shuffled KFold vs GroupKFold:** same model, same settings. The gap shows how much the score goes up
   when a country's years are spread across folds. Used only to explain why we group, never to choose a model.
2. **COVID-era stress test:** train on development-country rows up to 2018, test on development-country
   rows from 2019 to 2023. It does not use the hold-out countries.
   * `covid_period` is always 0 in the training years, so it is removed for this test.
   * Income group comes from the current WDI country list (2026), not the group each country had in each
     year, so it is removed for this test too.
   * It is a test on the current, revised WDI extract. Older versions of the data aren't available, so it
     doesn't show how the model would have done in real time.

## How to read the tuned CV scores

The tuned scores in notebook 04 are **model-selection results**. The same 5 folds were used to pick each
model's settings and then to report its score, so the scores are a little optimistic (the best of many
settings tends to look lucky). They are fine for comparing models, but they are not an unbiased estimate
of the error on new countries. That estimate comes only from the hold-out in notebook 05.

## Changes

**14 Dec 2026, notebook 04, after its first run and before its results were used.**

1. *Feature set per model.* The first run scored the RFECV variable set by CV on the same countries that
   were used to choose it. That is optimistic, because each test fold helped pick the variables: Ridge
   with the 3 chosen variables scored 2.38, but 2.54 when the selection was redone inside each fold.
   New rule: the RFECV set is scored with the Ridge elimination repeated inside each fold (keeping the
   same number of variables), and each model takes the set with the lower of **these** scores. In the
   first run this bias decided Ridge's feature set, so we changed it.
2. *SVR grid.* The best `epsilon` (1.0) was at the top of the grid. Our edge check also missed that the
   best `gamma` (0.01) was the smallest number in its grid, because that grid mixes numbers with
   `"scale"`. The check now looks only at the numbers, and the SVR grid is now `C` 1 to 100,
   `epsilon` 0.5 to 3, `gamma` 0.001 to 0.03 plus `"scale"`. Only development countries are used, so this
   doesn't touch the hold-out.
3. *Stress test.* The time-only test trains and tests on the same countries, which favours models that
   remember countries. We added a second version that shifts time **and** country (train on 2000-2018 of
   each fold's training countries, test on 2019-2023 of its test countries). Both are reported.

The model-choice rule itself did not change.
