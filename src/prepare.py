"""Turn a raw claims table (same columns as dataset.csv) into model features.

prepare_data() only applies fixed rules to each row and doesn't learn anything
from the data, so a single row and a whole file are handled exactly the same way.
The steps that do learn from data (imputing, scaling, one-hot encoding) are in
the sklearn pipelines in pipelines.py, so they only ever see the training fold.
"""
import numpy as np
import pandas as pd

TARGET = "annual_claim_cost"

# Never used as features, only known after the policy year is over
LEAKAGE_COLS = ["current_premium", "claim_count", "at_fault",
                "days_to_settlement", "police_report_filed"]

# These are the IDs.
ID_COLS = ["customer_id_hash", "agent_code"]

# Allowed values for each categorical column. Anything else is turned into "other",
# which the one-hot encoder hasn't seen and encodes as all zeros.
CATEGORIES = {
    "country": ["IL", "US", "GB", "DE", "IT", "FR", "ES", "PL", "BR", "JP"],
    "area_type": ["urban", "suburban", "rural"],
    "gender": ["M", "F"],
    "marital_status": ["single", "married", "divorced", "widowed"],
    "vehicle_type": ["small", "sedan", "suv", "sports", "pickup", "motorcycle"],
    "usage_type": ["commute", "admin_work", "leisure", "professional", "delivery"],
    "parking_type": ["garage", "street", "lot"],
}

# The different spellings of gender found in the data. Anything else counts as missing.
GENDER_MAP = {"m": "M", "male": "M", "man": "M", "f": "F", "female": "F", "woman": "F"}

RAW_NUMERIC = ["region_density", "winter_severity", "driver_age", "license_years",
               "prior_claims_5y", "no_claims_years", "violations_3y", "vehicle_age",
               "engine_hp", "vehicle_value", "safety_features_count", "has_telematics",
               "annual_km_estimated", "pct_intercity", "pct_night_driving"]

# Min and max of each numeric column in the training data.
SUPPORT = {"region_density": (4, 20_000), "driver_age": (18, 90), "license_years": (0, 73),
           "prior_claims_5y": (0, 6), "no_claims_years": (0, 30), "violations_3y": (0, 6),
           "vehicle_age": (0, 25), "engine_hp": (12, 650), "vehicle_value": (3_000, 700_000),
           "annual_km_estimated": (500, 120_000), "pct_intercity": (0, 90),
           "pct_night_driving": (0, 70)}

# Columns that aren't in SUPPORT but still have a fixed valid range.
# has_telematics is a 0/1 flag; the few 2s in the data are read as "has a device".
OTHER_LIMITS = {"has_telematics": (0, 1), "winter_severity": (0, 10),
                "safety_features_count": (0, 8)}

AGE_BINS = [0, 24, 34, 44, 54, 64, 74, 200]
AGE_LABELS = ["18-24", "25-34", "35-44", "45-54", "55-64", "65-74", "75+"]

ENGINEERED_NUMERIC = ["log_vehicle_value", "log_km", "km_missing", "prior_claims_missing",
                      "experience_ratio", "new_driver", "prior_claims_rate",
                      "hp_per_10k_value", "young_x_night", "risk_exposure"]
ENGINEERED_CATEGORICAL = ["age_band", "country_x_vehicle", "country_x_usage",
                          "vehicle_x_usage", "age_x_vehicle", "country_x_age"]

NUMERIC_FEATURES = RAW_NUMERIC + ENGINEERED_NUMERIC
CATEGORICAL_FEATURES = list(CATEGORIES) + ENGINEERED_CATEGORICAL
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def prepare_data(df):
    df = df.copy()

    # If a column is missing entirely (e.g. a stripped-down test file), add it as
    # empty. The imputers in the pipeline will fill it in.
    for col in RAW_NUMERIC + list(CATEGORIES):
        if col not in df.columns:
            df[col] = np.nan

    out = clean_numeric(df)

    df["gender"] = df["gender"].astype("string").str.strip().str.lower().map(GENDER_MAP)
    for col, allowed in CATEGORIES.items():
        out[col] = clean_category(df[col], allowed)

    add_engineered_features(out)
    return out[FEATURES]


def clean_numeric(df):
    out = pd.DataFrame({col: to_number(df[col]) for col in RAW_NUMERIC}, index=df.index)

    # 999999 km is how the data marks "unknown".
    km = out["annual_km_estimated"]
    out["annual_km_estimated"] = km.mask(km >= 900_000)

    # Ages below 16 or above 110 are typos, so treat them as missing.
    age = out["driver_age"]
    out["driver_age"] = age.mask((age < 16) | (age > 110))

    # Nobody can have held a licence for longer than they've been over 16.
    years_since_16 = (out["driver_age"] - 16).clip(lower=0)
    lic = out["license_years"]
    out["license_years"] = lic.mask(lic > years_since_16, years_since_16)

    # Keep every value inside the range seen in training. This matters for the Elastic
    # Net: it multiplies features together, so one absurd input (say a 5,000,000 car)
    # would blow up into an absurd prediction. Clipping keeps it at the edge instead.
    for col, (low, high) in {**SUPPORT, **OTHER_LIMITS}.items():
        out[col] = out[col].clip(low, high)

    return out


def add_engineered_features(out):
    age = out["driver_age"]
    lic = out["license_years"]
    hp = out["engine_hp"]
    value = out["vehicle_value"]
    km = out["annual_km_estimated"]
    night = out["pct_night_driving"]
    intercity = out["pct_intercity"]

    out["log_vehicle_value"] = np.log1p(value)
    out["log_km"] = np.log1p(km)
    out["km_missing"] = km.isna().astype(float)
    out["prior_claims_missing"] = out["prior_claims_5y"].isna().astype(float)

    out["experience_ratio"] = lic / (age - 16).clip(lower=1)
    out["new_driver"] = (lic < 2).astype(float).where(lic.notna())
    out["prior_claims_rate"] = out["prior_claims_5y"] / lic.clip(lower=1, upper=5)

    out["hp_per_10k_value"] = hp / (value / 10_000).clip(lower=0.1)
    out["young_x_night"] = (age < 25).astype(float) * night
    out["risk_exposure"] = np.log1p(hp) * (1 + night / 100) * (1 + intercity / 100)

    out["age_band"] = pd.cut(age, AGE_BINS, labels=AGE_LABELS).astype(object)

    out["country_x_vehicle"] = combine(out, "country", "vehicle_type")
    out["country_x_usage"] = combine(out, "country", "usage_type")
    out["vehicle_x_usage"] = combine(out, "vehicle_type", "usage_type")
    out["age_x_vehicle"] = combine(out, "age_band", "vehicle_type")
    out["country_x_age"] = combine(out, "country", "age_band")


def to_number(s):
    """Read numbers that may come in as text, like '22,000' or ' 1.5 '."""
    if s.dtype.kind in "biuf":
        return s.astype(float)
    text = s.astype("string").str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(text, errors="coerce").astype(float)


def clean_category(s, allowed):
    """Match values to `allowed` ignoring case and spaces. Unknown values become "other"."""
    by_lowercase = {value.lower(): value for value in allowed}
    # Back to object, because a blank pd.NA would crash the imputer later.
    s = s.astype("string").str.strip().str.lower().astype(object)
    return s.map(lambda v: by_lowercase.get(v, "other") if pd.notna(v) else np.nan).astype(object)


def combine(out, a, b):
    """Join two category columns into one, e.g. "US" + "suv" -> "US_suv"."""
    both = out[a].astype(object) + "_" + out[b].astype(object)
    return both.where(out[a].notna() & out[b].notna(), np.nan)
