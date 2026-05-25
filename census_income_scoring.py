"""
census_income_scoring.py
========================
Production scoring pipeline for the US Census Income classification task.
Loads the pre-trained champion model (full sklearn Pipeline) and scores new data.

Usage:
  python census_income_scoring.py --data-dir /path/to/csv/folder

  The --data-dir folder must contain:
    - census_income_learn.csv
    - census_income_test.csv

Pipeline Flow:
  1. LOAD ARTIFACTS      — Load champion_model.joblib (full pipeline: preprocessor + LightGBM)
  2. DATA INGESTION      — Load & merge train + test CSVs into a single consolidated dataset
  3. DATA CLEANING       — Whitespace strip, target creation, hidden-missing replacement, dtype reclassification
  4. FEATURE ENGINEERING — Financial assets, annual labor hours, macro sectors, immigration generation, mobility type
  5. SCORING             — Predict probabilities & hard labels using the champion pipeline
  6. GEO AGGREGATION     — State-level and region-level wealth concentration reports
  7. SERIALIZATION       — Save scored results and geo reports

Champion model: LightGBM (trained in notebook, loaded from models/)
"""

import argparse
import warnings
warnings.filterwarnings("ignore")

import logging
import os
import json
import time

import numpy as np
import pandas as pd
import joblib

from sklearn.base import BaseEstimator, TransformerMixin

# ════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════════

TARGET = "target"
WEALTH_THRESHOLDS = [0.5, 0.7, 0.8, 0.9]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "scoring_output")
os.makedirs(os.path.join(OUTPUT_DIR, "tables"), exist_ok=True)

COLUMN_NAMES = [
    "age", "class_of_worker", "detailed_industry_recode", "detailed_occupation_recode",
    "education", "wage_per_hour", "enroll_in_edu_inst_last_wk", "marital_stat",
    "major_industry_code", "major_occupation_code", "race", "hispanic_origin", "sex",
    "member_of_labor_union", "reason_for_unemployment", "full_or_part_time_employment_stat",
    "capital_gains", "capital_losses", "dividends_from_stocks", "tax_filer_stat",
    "region_of_previous_residence", "state_of_previous_residence",
    "detailed_household_and_family_stat", "detailed_household_summary_in_household",
    "instance_weight", "migration_code_change_in_msa", "migration_code_change_in_reg",
    "migration_code_move_within_reg", "live_in_this_house_1_year_ago",
    "migration_prev_res_in_sunbelt", "num_persons_worked_for_employer",
    "family_members_under_18", "country_of_birth_father", "country_of_birth_mother",
    "country_of_birth_self", "citizenship", "own_business_or_self_employed",
    "fill_inc_questionnaire_for_veterans_admin", "veterans_benefits",
    "weeks_worked_in_year", "year", "income",
]

RECLASSIFY_AS_CATEGORICAL = [
    "detailed_industry_recode",
    "detailed_occupation_recode",
    "num_persons_worked_for_employer",
]

CONTINUOUS_NUMERICAL = [
    "age", "wage_per_hour", "capital_gains", "capital_losses",
    "dividends_from_stocks", "instance_weight", "weeks_worked_in_year",
]

GEO_COLUMNS = ["state_of_previous_residence", "region_of_previous_residence"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("census_scoring")


# ════════════════════════════════════════════════════════════════════════
# RareCategoryBucketer must be importable for joblib to deserialize
# the fitted preprocessor inside the champion pipeline.
# ════════════════════════════════════════════════════════════════════════

class RareCategoryBucketer(BaseEstimator, TransformerMixin):
    """Merge categories appearing in < threshold fraction of rows into 'Infrequent'."""

    def __init__(self, threshold=0.01):
        self.threshold = threshold

    def fit(self, X, y=None):
        self.frequent_categories_ = {}
        self.n_features_in_ = X.shape[1] if hasattr(X, "shape") else len(X[0])
        X_df = pd.DataFrame(X)
        for col in X_df.columns:
            freq = X_df[col].value_counts(normalize=True)
            self.frequent_categories_[col] = set(freq[freq >= self.threshold].index)
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        for col in X_df.columns:
            frequent = self.frequent_categories_.get(col, set())
            X_df[col] = X_df[col].where(X_df[col].isin(frequent), other="Infrequent")
        return X_df.values

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.array(input_features)
        return np.array([f"x{i}" for i in range(self.n_features_in_)])


# ════════════════════════════════════════════════════════════════════════
# STAGE 1: LOAD PRE-TRAINED ARTIFACTS
# ════════════════════════════════════════════════════════════════════════

def load_artifacts():
    meta_path = os.path.join(BASE_DIR, "metadata", "pipeline_config.json")
    with open(meta_path) as f:
        config = json.load(f)
    log.info("Loaded pipeline config — champion: %s, %d features",
             config["champion_model"], len(config["all_features"]))

    pipeline_path = os.path.join(BASE_DIR, "models", "champion_model.joblib")
    pipeline = joblib.load(pipeline_path)
    log.info("Loaded champion pipeline → %s", pipeline_path)

    return config, pipeline


# ════════════════════════════════════════════════════════════════════════
# STAGE 2: DATA INGESTION
# ════════════════════════════════════════════════════════════════════════

def load_and_consolidate(data_dir: str) -> pd.DataFrame:
    train_path = os.path.join(data_dir, "census_income_learn.csv")
    test_path = os.path.join(data_dir, "census_income_test.csv")

    train_df = pd.read_csv(train_path, header=None, names=COLUMN_NAMES)
    test_df = pd.read_csv(test_path, header=None, names=COLUMN_NAMES)

    train_df["_source"] = "train"
    test_df["_source"] = "test"

    df = pd.concat([train_df, test_df], ignore_index=True)
    log.info("Data loaded — train: %d, test: %d, consolidated: %d rows",
             len(train_df), len(test_df), len(df))
    return df


# ════════════════════════════════════════════════════════════════════════
# STAGE 3: DATA CLEANING
# ════════════════════════════════════════════════════════════════════════

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()
    log.info("Whitespace stripped from all string columns")

    df[TARGET] = (df["income"] == "50000+.").astype(int)
    df = df.drop(columns=["income"])
    pos_rate = df[TARGET].mean()
    log.info("Target created — positive rate: %.4f (%.2f%%)", pos_rate, pos_rate * 100)

    df = df.replace("?", np.nan)
    df["hispanic_origin"] = df["hispanic_origin"].replace({"NA": np.nan, "Do not know": np.nan})
    log.info("Hidden missing values cleaned")

    for col in RECLASSIFY_AS_CATEGORICAL:
        df[col] = df[col].astype(str)
    for col in CONTINUOUS_NUMERICAL:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    log.info("Dtype reclassification complete")

    return df


# ════════════════════════════════════════════════════════════════════════
# STAGE 4: FEATURE ENGINEERING (identical to notebook cells 31-35)
# ════════════════════════════════════════════════════════════════════════

def fe_financial_assets(df: pd.DataFrame) -> pd.DataFrame:
    df["has_capital_gains"] = (df["capital_gains"] > 0).astype(int)
    df["has_dividends"] = (df["dividends_from_stocks"] > 0).astype(int)
    df["net_capital_flow"] = df["capital_gains"] - df["capital_losses"]
    return df


def fe_annual_labor_input(df: pd.DataFrame) -> pd.DataFrame:
    intensity_map = {
        "Full-time schedules": 40,
        "PT for non-econ reasons usually FT": 30,
        "PT for econ reasons usually FT": 25,
        "PT for econ reasons usually PT": 20,
        "Unemployed full-time": 0,
        "Unemployed part- time": 0,
        "Children or Armed Forces": 0,
        "Not in labor force": 0,
    }
    weekly_hours = df["full_or_part_time_employment_stat"].map(intensity_map).fillna(0)
    df["annual_labor_hours"] = df["weeks_worked_in_year"] * weekly_hours
    return df


def fe_macro_sectors(df: pd.DataFrame) -> pd.DataFrame:
    sector_map = {
        "Executive admin and managerial": "White-Collar",
        "Professional specialty": "White-Collar",
        "Technicians and related support": "White-Collar",
        "Adm support including clerical": "White-Collar",
        "Sales": "Pink-Collar",
        "Other service": "Pink-Collar",
        "Private household services": "Pink-Collar",
        "Protective services": "Pink-Collar",
        "Precision production craft & repair": "Blue-Collar",
        "Machine operators assmblrs & inspctrs": "Blue-Collar",
        "Transportation and material moving": "Blue-Collar",
        "Handlers equip cleaners etc": "Blue-Collar",
        "Farming forestry and fishing": "Blue-Collar",
        "Armed Forces": "Blue-Collar",
        "Not in universe": "Not in universe",
    }
    df["macro_economic_sector"] = df["major_occupation_code"].map(sector_map).fillna("Not in universe")
    return df


def fe_immigration_generation(df: pd.DataFrame) -> pd.DataFrame:
    us_values = {"United-States"}
    self_us = df["country_of_birth_self"].isin(us_values)
    mother_us = df["country_of_birth_mother"].isin(us_values)
    father_us = df["country_of_birth_father"].isin(us_values)

    conditions = [
        ~self_us,
        self_us & (~mother_us | ~father_us),
        self_us & mother_us & father_us,
    ]
    choices = ["1st Generation", "2nd Generation", "3rd+ Generation"]
    df["immigration_generation"] = np.select(conditions, choices, default="Unknown")
    return df


def fe_mobility_type(df: pd.DataFrame) -> pd.DataFrame:
    def classify_mobility(row):
        live = row["live_in_this_house_1_year_ago"]
        msa = row["migration_code_change_in_msa"] if pd.notna(row["migration_code_change_in_msa"]) else ""
        sunbelt = row["migration_prev_res_in_sunbelt"] if pd.notna(row["migration_prev_res_in_sunbelt"]) else ""

        if live == "Not in universe under 1 year old":
            return "Not applicable"
        if live == "Yes" or msa == "Nonmover":
            return "Stayer"
        if "Abroad" in msa:
            return "International Mover"
        if sunbelt == "Yes":
            return "Sunbelt Migrant"
        if msa in ("MSA to MSA", "NonMSA to MSA", "MSA to nonMSA", "NonMSA to nonMSA"):
            return "Regional Mover"
        if msa == "Same county":
            return "Local Mover"
        if live == "No":
            return "Regional Mover"
        return "Not applicable"

    df["mobility_type"] = df.apply(classify_mobility, axis=1)
    return df


def apply_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    log.info("Applying feature engineering...")
    df = fe_financial_assets(df)
    df = fe_annual_labor_input(df)
    df = fe_macro_sectors(df)
    df = fe_immigration_generation(df)
    log.info("Computing mobility type (row-wise — may take a moment)...")
    df = fe_mobility_type(df)
    log.info("Feature engineering complete — 7 features added")
    return df


# ════════════════════════════════════════════════════════════════════════
# STAGE 5: SCORE WITH CHAMPION PIPELINE
# ════════════════════════════════════════════════════════════════════════

def score_with_pipeline(df, config, pipeline):
    model_features = config["all_features"]

    missing = [f for f in model_features if f not in df.columns]
    if missing:
        log.error("Features missing from data: %s", missing)
        raise KeyError(f"Missing features required by trained model: {missing}")

    scorable_mask = df["age"] >= 15
    df_scorable = df[scorable_mask]
    df_under15 = df[~scorable_mask]
    log.info("Age split — %d scorable (age>=15), %d auto-zero (age<15)",
             len(df_scorable), len(df_under15))

    X_raw = df_scorable[model_features].copy()
    log.info("Selected %d model features from dataframe", len(model_features))

    log.info("Scoring %d rows with champion pipeline (preprocessing + LightGBM)...",
             len(df_scorable))
    probabilities = pipeline.predict_proba(X_raw)[:, 1]
    predictions = pipeline.predict(X_raw)

    scored_model = pd.DataFrame({
        "row_id": df_scorable.index.values,
        "source": df_scorable["_source"].values,
        "actual_target": df_scorable[TARGET].values,
        "wealth_probability": probabilities,
        "predicted_label": predictions,
    })

    scored_under15 = pd.DataFrame({
        "row_id": df_under15.index.values,
        "source": df_under15["_source"].values,
        "actual_target": df_under15[TARGET].values,
        "wealth_probability": 0.0,
        "predicted_label": 0,
    })

    scored = pd.concat([scored_model, scored_under15], ignore_index=False)
    scored = scored.sort_values("row_id").reset_index(drop=True)

    for col in GEO_COLUMNS:
        if col in df.columns:
            scored[col] = df[col].values

    pred_pos_rate = scored["predicted_label"].mean()
    actual_pos_rate = scored["actual_target"].mean()
    log.info("Scoring complete — predicted positive: %.4f, actual positive: %.4f",
             pred_pos_rate, actual_pos_rate)

    return scored


# ════════════════════════════════════════════════════════════════════════
# STAGE 6: MACRO-GEOGRAPHIC AGGREGATION
# ════════════════════════════════════════════════════════════════════════

def geo_aggregation(scored_df: pd.DataFrame, geo_col: str) -> pd.DataFrame:
    valid = scored_df[scored_df[geo_col].notna() & (scored_df[geo_col] != "Not in universe")].copy()

    agg = valid.groupby(geo_col).agg(
        N=("wealth_probability", "size"),
        mean_wealth_probability=("wealth_probability", "mean"),
    ).reset_index()

    for threshold in WEALTH_THRESHOLDS:
        col_name = f"pct_above_{int(threshold * 100)}"
        rates = valid.groupby(geo_col)["wealth_probability"].apply(
            lambda s, t=threshold: (s >= t).mean() * 100
        ).reset_index(name=col_name)
        agg = agg.merge(rates, on=geo_col)

    agg = agg.sort_values("mean_wealth_probability", ascending=False).reset_index(drop=True)
    agg.index = agg.index + 1
    agg.index.name = "rank"

    log.info("Geographic aggregation by '%s' — %d groups", geo_col, len(agg))
    return agg


# ════════════════════════════════════════════════════════════════════════
# STAGE 7: SAVE OUTPUTS
# ════════════════════════════════════════════════════════════════════════

def save_outputs(scored_df, state_report, region_report):
    scored_path = os.path.join(OUTPUT_DIR, "tables", "scored_results.csv")
    scored_df.to_csv(scored_path, index=False)
    log.info("Saved scored results → %s (%d rows)", scored_path, len(scored_df))

    state_path = os.path.join(OUTPUT_DIR, "tables", "geo_report_state.csv")
    state_report.to_csv(state_path)
    log.info("Saved state-level report → %s", state_path)

    region_path = os.path.join(OUTPUT_DIR, "tables", "geo_report_region.csv")
    region_report.to_csv(region_path)
    log.info("Saved region-level report → %s", region_path)


# ════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Score census data using the trained champion model."
    )
    parser.add_argument(
        "--data-dir", required=True,
        help="Path to folder containing census_income_learn.csv and census_income_test.csv"
    )
    args = parser.parse_args()

    log.info("=" * 80)
    log.info("CENSUS INCOME — PRODUCTION SCORING PIPELINE")
    log.info("=" * 80)
    t_start = time.time()

    config, pipeline = load_artifacts()

    df = load_and_consolidate(args.data_dir)

    df = clean_data(df)

    df = apply_feature_engineering(df)

    scored_df = score_with_pipeline(df, config, pipeline)

    log.info("-" * 60)
    log.info("MACRO-GEOGRAPHIC AGGREGATION")
    log.info("-" * 60)

    state_report = geo_aggregation(scored_df, "state_of_previous_residence")
    region_report = geo_aggregation(scored_df, "region_of_previous_residence")

    print("\n" + "=" * 100)
    print("STATE-LEVEL WEALTH CONCENTRATION REPORT")
    print("=" * 100)
    print(state_report.to_string())

    print("\n" + "=" * 100)
    print("REGION-LEVEL WEALTH CONCENTRATION REPORT")
    print("=" * 100)
    print(region_report.to_string())

    save_outputs(scored_df, state_report, region_report)

    elapsed = time.time() - t_start
    log.info("=" * 80)
    log.info("PIPELINE COMPLETE — %.1fs total", elapsed)
    log.info("  Rows scored:  %d", len(scored_df))
    log.info("  States:       %d", len(state_report))
    log.info("  Regions:      %d", len(region_report))
    log.info("  Output:       %s", os.path.abspath(OUTPUT_DIR))
    log.info("=" * 80)


if __name__ == "__main__":
    main()
