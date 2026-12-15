# Settings and functions shared by the five notebooks.

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

SEED = 42
TARGET = "life_exp"
RAW = "../data/raw/"
PROCESSED = "../data/processed/"

# WDI code: (column name, topic)
INDICATORS = {
    "SP.DYN.LE00.IN": ("life_exp", "Target"),
    "NY.GDP.PCAP.PP.KD": ("gdp_pc_ppp", "Economic"),
    "SH.XPD.CHEX.GD.ZS": ("health_exp_gdp", "Health system"),
    "SH.XPD.CHEX.PC.CD": ("health_exp_pc", "Health system"),
    "SH.IMM.IDPT": ("immun_dpt", "Health system"),
    "SH.IMM.MEAS": ("immun_measles", "Health system"),
    "SH.MED.PHYS.ZS": ("physicians", "Health system"),
    "SH.H2O.BASW.ZS": ("water_basic", "Infrastructure"),
    "SH.STA.BASS.ZS": ("sanitation_basic", "Infrastructure"),
    "EG.ELC.ACCS.ZS": ("electricity", "Infrastructure"),
    "SP.URB.TOTL.IN.ZS": ("urban_pop", "Population"),
    "SP.DYN.TFRT.IN": ("fertility", "Population"),
    "SP.POP.GROW": ("pop_growth", "Population"),
    "SN.ITK.DEFC.ZS": ("undernourish", "Health and nutrition"),
    "SH.DYN.AIDS.ZS": ("hiv_prev", "Health and nutrition"),
    "EN.ATM.PM25.MC.M3": ("pm25", "Environment"),
    "SE.SEC.ENRR": ("sec_enrol", "Education"),
}

NUM_FEATURES = [
    "log_gdp_pc", "health_exp_gdp", "log_health_exp_pc", "immun_dpt", "immun_measles",
    "water_basic", "sanitation_basic", "electricity", "urban_pop", "fertility", "pop_growth",
    "undernourish", "log1p_hiv_prev", "pm25", "sec_enrol", "year", "covid_period",
]
CAT_FEATURES = ["region", "income_group"]

SCORING = {"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"}


def add_features(df):
    df = df.copy()
    df["log_gdp_pc"] = np.log(df["gdp_pc_ppp"])
    df["log_health_exp_pc"] = np.log(df["health_exp_pc"])
    df["log1p_hiv_prev"] = np.log1p(df["hiv_prev"])
    df["covid_period"] = df["year"].isin([2020, 2021, 2022]).astype(int)
    return df


def load_split(which):
    df = pd.read_csv(PROCESSED + "wdi_clean.csv")
    df = df[df["split"] == which].reset_index(drop=True)
    return add_features(df)


def group_folds():
    return GroupKFold(n_splits=5, shuffle=True, random_state=SEED)


def preprocessor(num_features, cat_features, scale):
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    parts = []
    if num_features:
        parts.append(("num", Pipeline(num_steps), list(num_features)))
    if cat_features:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(cat_features)))
    return ColumnTransformer(parts, verbose_feature_names_out=False)


def make_models(num_features, cat_features):
    return {
        "Dummy (median)": Pipeline([("prep", preprocessor(num_features, cat_features, False)),
                                    ("model", DummyRegressor(strategy="median"))]),
        "Ridge": Pipeline([("prep", preprocessor(num_features, cat_features, True)),
                           ("model", Ridge(alpha=1.0))]),
        "SVR (RBF)": Pipeline([("prep", preprocessor(num_features, cat_features, True)),
                               ("model", SVR(kernel="rbf"))]),
        "Random Forest": Pipeline([("prep", preprocessor(num_features, cat_features, False)),
                                   ("model", RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1))]),
    }


def metrics(y_true, y_pred):
    return {"mae": mean_absolute_error(y_true, y_pred),
            "rmse": root_mean_squared_error(y_true, y_pred),
            "r2": r2_score(y_true, y_pred)}


def cv_table(cv_out):
    # cross_validate gives negative errors, so flip the sign for MAE and RMSE
    row = {}
    for m in SCORING:
        values = cv_out["test_" + m] if m == "r2" else -cv_out["test_" + m]
        row[m + "_mean"] = np.mean(values)
        row[m + "_std"] = np.std(values)
    return pd.Series(row)
