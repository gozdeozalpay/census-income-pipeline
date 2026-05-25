# Census-Income Classification Pipeline — Summary

## Objective

Build a supervised binary classification pipeline predicting whether a US individual earns above or below $50,000/year using the UCI Census-Income (KDD) dataset (~300,000 records, 1994-1995 Current Population Surveys). Beyond prediction, the pipeline surfaces **actionable policy levers** for public-sector decision-makers.

---

## Pipeline Architecture

| Stage | What Was Done |
|-------|--------------|
| **1. Data Import & Cleaning** | Loaded raw census CSVs, assigned column headers from metadata, stripped whitespace, mapped target to binary (1 = >$50K), replaced hidden missing values (`?`, `NA`, `Do not know`) with `NaN`, reclassified integer-coded categoricals. |
| **2. Exploratory Data Analysis** | Univariate distributions, categorical target-rate breakdowns, bivariate heatmaps, Pearson correlations, Chi-Square tests with Cramer's V effect sizes. |
| **3. Feature Engineering & Selection** | Engineered 7 domain-specific features, applied two-rule Cramer's V screen to drop 15 low-signal columns (41 -> 26 features). |
| **4. Preprocessing Pipeline** | Built asymmetric preprocessing branches for LR (binning, log-transform, z-score, OHE with drop) vs. tree models (raw numericals, full OHE). |
| **5. Model Training** | Trained 3 models with two-layer imbalance strategy (instance_weight + class_weight/scale_pos_weight), optimized via RandomizedSearchCV on F1. |
| **6. Model Assessment** | PR-AUC champion selection, lift/gains analysis, algorithmic fairness audit (Disparate Impact Ratio), SHAP explainability. |
| **8. Executive Interpretation** | Global Surrogate Tree (Policy Recipe) + Extreme Archetype Contrast Matrix for non-technical stakeholders. |

---

## Key Data Decisions

- **Age < 15 filter:** Removed all individuals under 15 — every single one has target = 0, and all employment features are "Not in universe." Including them inflates accuracy without adding signal.
- **Two-layer imbalance strategy:**
  - Layer 1: Census Bureau `instance_weight` as `sample_weight` (demographic fairness correction, not class balancing).
  - Layer 2: `class_weight='balanced'` (LR, RF) / `scale_pos_weight` ~12x (LightGBM) to penalize minority-class misclassification.
- **Asymmetric preprocessing:** LR gets age binning + log transforms + z-score scaling + OHE with reference drop. Tree models get raw numericals + full OHE. Different model families need different data representations.

---

## Engineered Features (7 total)

| Feature | Description | Signal |
|---------|-------------|--------|
| `has_capital_gains` | Binary flag (4.9% non-zero) | Income rate jumps 6.9% -> 32.7% (4.7x) |
| `has_dividends` | Binary flag (13.9% non-zero) | Strong wealth indicator |
| `net_capital_flow` | capital_gains - capital_losses | Pearson r ~ 0.23 with target |
| `annual_labor_hours` | weeks_worked x employment intensity | High earners avg 950 hrs vs. 504 (1.9x) |
| `macro_economic_sector` | 15 occupation codes -> 4 sectors | White-Collar 17.8% vs. Blue-Collar 6.0% (V=0.24) |
| `immigration_generation` | 1st/2nd/3rd+ from birth countries | 3rd+ Gen 8.5% vs. 1st Gen 6.0% (V=0.03) |
| `mobility_type` | 6 stability categories from migration vars | Stayers 8.2% vs. International 4.2% (V=0.03) |

**Dimensionality reduction:** 15 columns dropped via Cramer's V screen (V<3% unconditionally; V<10% + dof>20). Country-of-birth columns dropped as raw but preserved via `immigration_generation`.

---

## Model Performance Results

### Champion Selection: LightGBM (highest test PR-AUC)

| Model | Test F1 | Test PR-AUC | Test ROC-AUC | Train-Test F1 Gap |
|-------|---------|-------------|-------------|-------------------|
| **LightGBM** | **0.493** | **0.668** | **0.937** | 0.005 |
| Random Forest | 0.422 | 0.567 | 0.916 | 0.001 |
| Logistic Regression | 0.427 | 0.283 | 0.869 | 0.004 |

All models show minimal overfitting (train-test F1 gap < 1 pp).

### Best Hyperparameters

| Model | Best Parameters |
|-------|----------------|
| **LightGBM** | `learning_rate=0.05`, `max_depth=5`, `n_estimators=300`, `num_leaves=15`, `min_child_samples=50` |
| Random Forest | `max_depth=10`, `n_estimators=200`, `min_samples_leaf=100`, `max_features=sqrt` |
| Logistic Regression | `C=0.01`, `penalty=L1` |

### Lift & Gains (Champion Model)

| Decile | Lift | Cumulative Gain |
|--------|------|----------------|
| Top 10% | **6.8x** | 68.1% |
| Top 20% | 1.8x | 86.6% |
| Top 30% | 0.7x | 93.4% |

The top decile captures 68% of all high earners at 6.8x random baseline — strong business ROI.

---

## EDA Key Findings

- **Education** is the strongest categorical predictor: Professional degree holders reach 54% income rate vs. 0.1% for <1st grade (~500x gradient).
- **Sex** shows a 4:1 gap: males 13.6% vs. females 3.3%, persistent across education/occupation levels.
- **Education x Occupation interaction:** Doctorate + Executive/Managerial = 68.7% income rate (9x baseline). Master's in blue-collar drops to 34.3%. Neither alone determines income.
- **Marital Status x Sex:** Married-civilian males 19.1% vs. married-civilian females 3.6% (5.3:1 gap within same marital category). The high overall married income rate is almost entirely driven by married men.
- **Self-employed-incorporated** workers reach 34.7% — highest of any employment class. Medical x Self-employed-incorporated hits 68.3%.
- **Country of birth:** India (18.7%) and Iran (~17-18%) show highest income rates — likely skilled immigration selection bias.
- **Financial features** are extremely right-skewed: 90-95% have zero capital gains/dividends, but non-zero values are highly predictive.

---

## SHAP Explainability Results

### LightGBM Top 5 Features (by mean |SHAP|)

1. **`weeks_worked_in_year`** — Full-year employment is the gateway to high income (threshold effect).
2. **`age`** — Non-linear career progression arc; SHAP increases through prime working years then plateaus.
3. **`sex: Female`** — Consistently pushes predictions toward lower income (structural gender gap).
4. **`dividends_from_stocks`** — Sharp zero/non-zero discontinuity as wealth indicator.
5. **`tax_filer_stat: Nonfiler`** — Powerful negative signal, effectively a binary poverty indicator.

### Cross-Model Agreement

All 3 models converge on the same core predictors (weeks_worked, age, education, capital_gains, sex) but use them differently:
- LR relies on capital_gains magnitude (+1,570 coefficient) and education dummies.
- LightGBM exploits non-linear interactions and ranks weeks_worked #1.
- RF and LightGBM elevate dividends_from_stocks higher than LR (trees capture zero/non-zero discontinuity better).

---

## Algorithmic Fairness Audit

The Disparate Impact Ratio (80% rule) is applied across sex, age group, and race. The champion model's predictions are evaluated per protected group for precision, recall, F1, false positive rate, and predicted positive rate.

---

## Executive Interpretation

### Global Surrogate Tree (Fidelity R² = 0.530)

A 3-level, 8-leaf decision tree approximating the champion LightGBM using only 3 features:

| Rule | P(>$50K) | Population |
|------|----------|------------|
| Works >= 46 wks AND dividends > $9.50 AND Male | **84.4%** | 4.6% |
| Works >= 46 wks AND dividends > $9.50 AND Female | **55.4%** | 3.1% |
| Works >= 46 wks AND no dividends AND Male | **45.4%** | 23.1% |
| Works >= 46 wks AND no dividends AND Female | **21.4%** | 19.6% |
| Works < 46 wks AND no dividends AND no capital flow | **6.3%** | 44.8% |

**Key insight:** Employment continuity and capital accumulation dominate. Education does not appear in the surrogate tree — its effect is mediated through employment and sector. The gender gap persists at every branch (29 pp with dividends, 24 pp without).

### Extreme Archetype Contrast

| Feature | Affluent (Top 10%) | Vulnerable (Bottom 10%) | Ratio |
|---------|-------------------|------------------------|-------|
| `weeks_worked` | 49.8 wks | 4.8 wks | **10x** |
| `annual_labor_hours` | 1,008 hrs | 49 hrs | **20x** |
| `dividends` | $1,510 | $0.85 | **1,777x** |
| `capital_gains` | $4,442 | $15.20 | **292x** |
| `age` | 46.6 yrs | 22.8 yrs | **2.0x** |
| `education` (mode) | Bachelors | 9th grade | — |
| `sex` (mode) | Male | Female | — |
| `sector` (mode) | White-Collar | Not in universe | — |

The vulnerable archetype is young (22.8 yrs), unmarried, not yet in the workforce. Policy should distinguish **structural vulnerability** (barriers to entry) from **lifecycle stage** (not yet working age).

---

## Scoring Pipeline — How to Run

A standalone production scoring script (`census_income_scoring.py`) is included to score new census data using the trained champion model. It loads the saved `champion_model.joblib` pipeline (preprocessor + LightGBM), applies the same data cleaning and feature engineering steps from the notebook, and produces scored results with geographic wealth concentration reports.

### Prerequisites

```bash
pip install -r requirements.txt
```

### Usage

```bash
python census_income_scoring.py --data-dir /path/to/csv/folder
```

The `--data-dir` folder must contain the raw census CSV files:
- `census_income_learn.csv`
- `census_income_test.csv`

### What It Does

1. Loads the champion pipeline from `models/champion_model.joblib`
2. Ingests and merges train + test CSVs into a single dataset
3. Applies data cleaning (whitespace, missing values, dtype fixes)
4. Engineers all 7 features (financial indicators, labor hours, macro sector, immigration generation, mobility type)
5. Scores all records (age < 15 are auto-assigned probability 0)
6. Generates state-level and region-level wealth concentration reports

### Output

Results are saved to `scoring_output/tables/`:

| File | Description |
|------|-------------|
| `scored_results.csv` | Per-record predictions (row_id, source, actual_target, wealth_probability, predicted_label) |
| `geo_report_state.csv` | Mean wealth probability and threshold breakdowns by state (49 states) |
| `geo_report_region.csv` | Mean wealth probability and threshold breakdowns by region (5 regions) |

---

## Artifacts Produced

| Type | Files |
|------|-------|
| **Models** | `models/champion_model.joblib`, `models/surrogate_tree.joblib` |
| **Config** | `metadata/pipeline_config.json` |
| **Figures** | ROC/PR curves, SHAP beeswarm plots (all 3 models), surrogate tree visualization, lift/gains charts, EDA heatmaps, engineered feature distributions |
| **Scoring** | `census_income_scoring.py` — standalone production scoring script |

---

## Future Improvements & Strategic Actions

### Future Improvements (Modeling)

1. **Algorithmic Fairness** — Actively balance predictions across age, gender, and race to prioritize equity without compromising performance.
2. **Advanced Modeling** — Explore ensemble methods — combining multiple algorithms — to achieve a superior balance of precision and fairness.
3. **Temporal Validation** — Test against multi-year data to ensure logic remains robust across varying economic growth and recession cycles.

### Strategic Actions (Policy)

1. **Targeted Career Equity** — Implement strict equal-pay audits and direct hiring pipelines for minority graduates to equalize wealth-building power.
2. **Eliminate Caregiver Penalty** — Fund universal childcare and expanded paid leave to support continuous employment for women without financial loss.
3. **Rebuild Left-Behind Regions** — Use the model's low-ranked region data to prioritize federal infrastructure investment in rural and midwestern areas.
