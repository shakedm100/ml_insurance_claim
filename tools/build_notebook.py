"""Builds notebook.ipynb from the cell list below plus the source modules in src/.

Run:  .venv/Scripts/python tools/build_notebook.py
Then: .venv/Scripts/jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
"""
import json
import pathlib

import nbformat as nbf

ROOT = pathlib.Path(__file__).resolve().parents[1]
import re
_md = (ROOT / "tools" / "commentary.md").read_text(encoding="utf8")
COMMENTARY = {k: v.strip() for k, v in re.findall(r"<!-- (\w+) -->\n(.*?)(?=\n<!-- \w+ -->|\Z)", _md, flags=re.S)}

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


def note(key):
    """Analyst commentary written after looking at the executed results."""
    if key in COMMENTARY:
        md(COMMENTARY[key])


# ---------------------------------------------------------------------------
md("""
# Predicting Annual Motor Insurance Claim Cost

The goal is to predict `annual_claim_cost` in NIS for a new customer at the start of the policy year, using only what the insurer knows when the contract is signed.

The sections are:

0. Setup
1. The raw data
2. Data leakage
3. Data exploration: age trend and strategy by age group
4. `prepare_data`
5. Models and 10-fold CV
6. What the Elastic Net says about age
7. Complexity curve
8. Error analysis and expensive-driver flag
9. Fairness analysis
10. Saving `model.pkl` and testing it

I use `random_state=42` everywhere there is randomness, so the results can be reproduced.
""")

code("""
import os, sys, json, warnings
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")   # avoids an OpenBLAS thread warning on many-core PCs
sys.path.insert(0, "src")
warnings.filterwarnings("ignore", category=FutureWarning)
# ElasticNetCV walks a path of 20 alphas; the smallest ones (much weaker regularisation than the one selected)
# can stop at max_iter and warn. The selected model's convergence is checked explicitly in section 6.
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import joblib
from scipy.stats import norm
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, ElasticNet, ElasticNetCV
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

pd.set_option("display.width", 160); pd.set_option("display.max_columns", 40)
RANDOM_STATE = 42
FIG = "reports/figures"; os.makedirs(FIG, exist_ok=True)
RESULTS = {}

# Chart style: one validated categorical palette, recessive grid, text in ink colours.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False, "legend.labelcolor": INK2,
    "lines.linewidth": 2, "font.size": 10,
})
shekel = mtick.FuncFormatter(lambda v, _: f"₪{v:,.0f}")

df = pd.read_csv("data/dataset.csv")
TARGET = "annual_claim_cost"
y = df[TARGET].to_numpy(dtype=float)
print(df.shape)
df.head()
""")

# ---------------------------------------------------------------------------
md("""
## 1. The raw data

The dataset has 45,000 rows. Each row is one driver's policy for one year, with 29 columns and the target. I start by checking the column types, the missing values and any values that look wrong, because `prepare_data` will have to handle the same problems in the test file.
""")

code("""
profile = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing_%": (df.isna().mean() * 100).round(1),
                        "n_unique": df.nunique()})
profile
""")

code("""
vv_num = pd.to_numeric(df["vehicle_value"], errors="coerce")
issues = pd.Series({
    "gender spelled 8 different ways (M, m, Male, male, F, ...)": int((~df["gender"].isin(["M", "F"])).sum()),
    "vehicle_value stored as text with thousands separator ('22,000')": int(vv_num.isna().sum()),
    "annual_km_estimated = 999999 (placeholder for 'unknown')": int((df["annual_km_estimated"] == 999999).sum()),
    "annual_km_estimated missing": int(df["annual_km_estimated"].isna().sum()),
    "prior_claims_5y missing": int(df["prior_claims_5y"].isna().sum()),
    "has_telematics = 2 (field is defined as 0/1)": int((df["has_telematics"] == 2).sum()),
    "license_years > driver_age - 16 (impossible)": int((df["license_years"] > df["driver_age"] - 16).sum()),
}, name="rows")
RESULTS["data_issues"] = issues.to_dict()
issues.to_frame()
""")

code("""
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
pos = y[y > 0]
ax[0].hist(np.log10(pos), bins=60, color=BLUE, edgecolor="white", linewidth=0.5)
ax[0].set_title("Claim cost, drivers with a claim (log scale)")
ax[0].set_xlabel("annual_claim_cost (₪)"); ax[0].set_ylabel("drivers")
ax[0].xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"₪{10**v:,.0f}"))
q = np.quantile(y, [0.5, 0.65, 0.75, 0.9, 0.95, 0.99])
ax[1].bar(["median", "65%", "75%", "90%", "95%", "99%"], q, color=BLUE, width=0.6)
for i, v in enumerate(q):
    ax[1].text(i, v, f"₪{v:,.0f}", ha="center", va="bottom", color=INK, fontsize=9)
ax[1].set_title("Quantiles of annual_claim_cost (all drivers)"); ax[1].yaxis.set_major_formatter(shekel)
plt.tight_layout(); plt.savefig(f"{FIG}/target_distribution.png"); plt.show()

RESULTS["target"] = {"mean": float(y.mean()), "std": float(y.std()), "share_zero": float((y == 0).mean()),
                     "share_over_10k": float((y > 10_000).mean()), "max": float(y.max()),
                     "q99": float(np.quantile(y, 0.99))}
RESULTS["target"]
""")

note("data")

# ---------------------------------------------------------------------------
md("""
## 2. Data leakage: which columns can be used?

The file is a snapshot from the end of the policy year, but the model is used at the start of it. I went over every column and asked when the insurer learns it:

| Column(s) | Known at signing? | Decision |
|---|---|---|
| driver, vehicle, usage and geography fields (21 columns) | Yes, they are in the application form | Used as features |
| `current_premium` | No, it is an end-of-year value that may already reflect the year's claims | Dropped (leakage) |
| `claim_count` | No, it counts the claims made during the year | Dropped (leakage) |
| `at_fault`, `days_to_settlement`, `police_report_filed` | No, they exist only if a claim happened, so even a missing value reveals "no claim" | Dropped (leakage) |
| `customer_id_hash` | Yes, but it is a random ID with no meaning | Dropped (identifier) |
| `agent_code` | Yes, but it is an ID with 300 values. I tried adding it with target encoding inside the CV pipeline, and the RMSE changed by 0 NIS | Dropped (identifier) |

The table below shows why this matters. The leaking fields correlate with the target much more than the legitimate ones do. A model that uses them would look great in CV and then fail on new customers.
""")

code("""
from prepare import LEAKAGE_COLS, ID_COLS
leak_corr = df[LEAKAGE_COLS + ["prior_claims_5y", "engine_hp", "violations_3y"]].corrwith(df[TARGET]).round(3)
leak_corr.to_frame("corr with target")
""")

# ---------------------------------------------------------------------------
md("""
## 3. Data exploration

### 3.1 One-variable linear model: cost by driver age

The manager asked for a straight-line trend of the expected cost by age, for ages 0 to 100. The model uses only `driver_age`.
""")

code("""
age_lr = LinearRegression().fit(df[["driver_age"]], y)
ages = np.arange(0, 101)
trend = age_lr.predict(pd.DataFrame({"driver_age": ages}))
by_age = df.groupby("driver_age")[TARGET].agg(["mean", "size"])
RESULTS["age_lr"] = {"intercept": float(age_lr.intercept_), "slope": float(age_lr.coef_[0]),
                     "pred_18": float(age_lr.predict(pd.DataFrame({"driver_age": [18]}))[0]),
                     "pred_90": float(age_lr.predict(pd.DataFrame({"driver_age": [90]}))[0]),
                     "pred_0": float(trend[0]), "pred_100": float(trend[-1]),
                     "r2": float(age_lr.score(df[["driver_age"]], y))}

fig, ax = plt.subplots(figsize=(10, 4.6))
lo, hi = df["driver_age"].min(), df["driver_age"].max()
ax.axvspan(0, lo, color="#f3f3f3", zorder=0); ax.axvspan(hi, 100, color="#f3f3f3", zorder=0)
ax.text(lo / 2, 8900, "no drivers\\nunder 18\\n(line is a\\nguess here)", ha="center", va="top", color=INK2, fontsize=8.5)
ax.text((hi + 100) / 2, 8900, "no data\\nover 90", ha="center", va="top", color=INK2, fontsize=8.5)
ax.scatter(by_age.index, by_age["mean"], s=np.clip(by_age["size"] / 12, 8, 60), color=BLUE, alpha=0.55,
           edgecolor="white", linewidth=0.8, label="actual average cost at that age (dot size = number of drivers)")
ax.plot(ages[(ages >= lo) & (ages <= hi)], trend[(ages >= lo) & (ages <= hi)], color=ORANGE, label="straight-line trend")
ax.plot(ages[ages < lo], trend[ages < lo], color=ORANGE, linestyle="--")
ax.plot(ages[ages > hi], trend[ages > hi], color=ORANGE, linestyle="--")
s = RESULTS["age_lr"]["slope"]
ax.annotate(f"each extra year of age: {'+' if s > 0 else '−'}₪{abs(s):,.0f} per year on average",
            xy=(55, age_lr.predict(pd.DataFrame({"driver_age": [55]}))[0]), xytext=(52, 5600),
            color=INK, fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.set_xlim(0, 100); ax.set_ylim(0, 9000); ax.yaxis.set_major_formatter(shekel)
ax.set_xlabel("driver age"); ax.set_ylabel("average annual claim cost")
ax.set_title("Expected claim cost falls with age, but the straight line hides a U-shape")
ax.legend(loc="lower left", fontsize=8.5)
plt.tight_layout(); plt.savefig(f"{FIG}/age_trend.png"); plt.show()
RESULTS["age_lr"]
""")

note("age_trend")

md("""
### 3.2 Strategy by age group

A driver counts as expensive if their annual claim cost is above 10,000 NIS, which is true for 9.2% of all drivers. As the assignment allows, I assume that cost is normally distributed within each age group. The probability that a driver is expensive is then:

P(cost > 10,000) = 1 − Φ((10,000 − μ) / σ)

where μ is the mean cost of the age group, σ is its standard deviation and Φ is the standard normal cumulative distribution function. The table shows this probability next to the share that was actually observed.
""")

code("""
dec_bins = [17, 24, 29, 39, 49, 59, 69, 79, 120]
dec_labels = ["18-24", "25-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]
g = df.assign(decade=pd.cut(df["driver_age"], dec_bins, labels=dec_labels)).groupby("decade", observed=True)[TARGET]
dec = pd.DataFrame({"drivers": g.size(), "mean_cost": g.mean(), "std_cost": g.std(),
                    "observed_share_over_10k": g.apply(lambda s: (s > 10_000).mean())})
dec["normal_P_over_10k"] = 1 - norm.cdf((10_000 - dec["mean_cost"]) / dec["std_cost"])
overall = (y > 10_000).mean()
dec["risk_vs_average"] = dec["observed_share_over_10k"] / overall
RESULTS["decades"] = dec.round(4).reset_index().to_dict(orient="records")
dec.round(3)
""")

code("""
fig, ax = plt.subplots(figsize=(10, 4))
x = np.arange(len(dec)); w = 0.38
ax.bar(x - w/2 - 0.01, dec["observed_share_over_10k"] * 100, w, color=BLUE, label="observed share > ₪10k")
ax.bar(x + w/2 + 0.01, dec["normal_P_over_10k"] * 100, w, color=ORANGE, label="normal-model probability")
ax.axhline(overall * 100, color=INK2, lw=1, ls="--"); ax.text(len(dec) - 0.5, overall * 100 + 0.4, f"all drivers {overall:.1%}", ha="right", color=INK2, fontsize=9)
ax.set_xticks(x, dec.index); ax.set_ylabel("% of drivers costing > ₪10,000"); ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
ax.set_title("Chance of an expensive driver, by age group")
ax.legend(loc="upper right")
plt.tight_layout(); plt.savefig(f"{FIG}/decade_risk.png"); plt.show()
""")

note("decades")

# ---------------------------------------------------------------------------
md("""
## 4. `prepare_data`

The next two cells write `src/prepare.py` and `src/pipelines.py`, and the cell after them imports both. This way the notebook and the files always contain the same code.

How `prepare_data` works:
* **Fixed rules for each row.** It learns nothing from the data it receives, so a row gets the same output whether it is processed alone or in the full file.
* **Learning happens in the pipeline.** Everything that learns from data, such as median imputation, scaling and one-hot encoding, is a step of the scikit-learn `Pipeline`. In CV, it is fitted on the training folds only.
* **Missing values.** Missing numbers are filled by the pipeline with the median of the training fold. A 0/1 missing-indicator column is added, because missingness predicts cost (section 9). A blank category is encoded as all zeros, like an unseen one, because no category was blank in training. A column that is missing from the file is added as empty.
* **Unseen input.** A category outside the known list becomes `other`, and `OneHotEncoder(handle_unknown="ignore")` encodes any value not seen in training as all zeros. The model then gives a sensible average prediction instead of an error.
* **Impossible values.** License years are limited to age − 16, and numeric fields are limited to the range seen in training. For example, vehicle value stays between 3,000 and 700,000 NIS. The Elastic Net multiplies features by each other, so without these limits one extreme input could produce an absurd prediction.
""")

code("%%writefile src/prepare.py\n" + (ROOT / "src" / "prepare.py").read_text(encoding="utf8"))
code("%%writefile src/pipelines.py\n" + (ROOT / "src" / "pipelines.py").read_text(encoding="utf8"))

code("""
import importlib, prepare, pipelines
importlib.reload(prepare); importlib.reload(pipelines)
from prepare import prepare_data, FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES, RAW_NUMERIC, CATEGORIES
from pipelines import make_elastic_net, make_random_forest, make_preprocessor

raw = df.drop(columns=[TARGET])
X = prepare_data(raw)
print("prepared shape:", X.shape)
assert not set(LEAKAGE_COLS + ID_COLS) & set(X.columns), "leakage column in features!"

# Robustness checks the external test file will rely on
one_row = prepare_data(raw.iloc[[0]])
assert one_row.equals(X.iloc[[0]]), "single-row output differs"
assert prepare_data(raw.iloc[:500]).equals(X.iloc[:500]), "batch output differs"
weird = raw.iloc[:4].copy()
weird.loc[weird.index[0], ["country", "gender", "vehicle_type"]] = ["CN", " FEMALE ", "truck"]
weird.loc[weird.index[1], ["vehicle_value", "annual_km_estimated", "driver_age"]] = [None, 999999, None]
weird.loc[weird.index[2], "vehicle_value"] = "1,250,000"
weird.loc[weird.index[3], ["country", "vehicle_type", "usage_type"]] = None   # blank categories
weird = weird.drop(columns=["pct_night_driving"])          # a whole column missing
weird_X = prepare_data(weird)
weird_X[["country", "gender", "vehicle_type", "vehicle_value", "annual_km_estimated", "km_missing", "driver_age", "age_band", "pct_night_driving"]]
""")

md("""
### 4.1 Engineered features

I added 16 features to the cleaned columns. The table gives the formula of each one and the reason for adding it.
""")

code("""
feature_table = pd.DataFrame([
    ("km_missing", "1 if annual km is empty or the 999999 code", "Drivers who do not report mileage cost about 88% more"),
    ("prior_claims_missing", "1 if prior_claims_5y is empty", "Separates 'unknown' from 'zero'"),
    ("log_vehicle_value", "log(1 + vehicle_value)", "Values are right-skewed, with a few very expensive cars"),
    ("log_km", "log(1 + annual_km)", "Each extra km adds less risk than the one before"),
    ("experience_ratio", "license_years / (driver_age − 16)", "Catches drivers who are inexperienced for their age"),
    ("new_driver", "1 if license_years < 2", "The first two years of driving are the riskiest"),
    ("prior_claims_rate", "prior_claims_5y / min(max(license_years,1), 5)", "2 claims in 2 years of driving are worse than 2 claims in 5 years"),
    ("hp_per_10k_value", "engine_hp / (vehicle_value / 10,000)", "Power relative to the car's value"),
    ("young_x_night", "1[age < 25] × pct_night_driving", "Night driving is more dangerous for young drivers"),
    ("risk_exposure", "log(1 + hp) × (1 + night%/100) × (1 + intercity%/100)", "Combines engine power with time on risky roads"),
    ("age_band", "driver_age binned 18-24 … 75+", "Lets a linear model fit the U-shape"),
    ("country_x_vehicle", "country + '_' + vehicle_type", "A US sports car costs far more than 'US' and 'sports' added together"),
    ("country_x_usage", "country + '_' + usage_type", "The risk of delivery and professional driving differs by country"),
    ("vehicle_x_usage", "vehicle_type + '_' + usage_type", "For example, delivery motorcycles vs leisure motorcycles"),
    ("age_x_vehicle", "age_band + '_' + vehicle_type", "Young drivers in sports cars or on motorcycles"),
    ("country_x_age", "country + '_' + age_band", "The age curve differs by country"),
], columns=["feature", "formula", "motivation"])
RESULTS["feature_table"] = feature_table.to_dict(orient="records")
feature_table
""")

# ---------------------------------------------------------------------------
md("""
## 5. Models and 10-fold cross-validation

I compare three models:
* **Linear regression** on the cleaned raw columns, as a baseline.
* **Elastic Net** with the product of every pair of features. I tune α and `l1_ratio` with an inner 3-fold CV inside each training fold, so the held-out fold is never used for tuning.
* **Random Forest**, where `min_samples_leaf` is chosen with the complexity curve in section 7.

All models are evaluated on the same 10 folds, so I can compare them fold by fold. In each fold, the whole pipeline is fitted again on the other 9 folds.

**Why pairwise products?**

A prior claim raises the cost by a similar percentage in most countries, and so by many more shekels in expensive countries. A plain linear model has one slope per feature, so it cannot express that. A product such as `prior_claims_5y × country_US` adds a slope for US drivers only. The next cell checks this on the data: the first table is the mean cost by number of prior claims, and the second divides it by the cost of drivers with no prior claims.
""")

code("""
# Evidence that cost is multiplicative: average cost by prior claims, divided by the cost of 0-prior-claim
# drivers in the same country. The *ratio* is about the same everywhere, so the ₪ effect of a prior claim
# is ~4x larger in the US than in Brazil. An additive model (one coefficient for prior claims) cannot fit that.
mult = (pd.DataFrame({"prior": X["prior_claims_5y"].clip(upper=3), "country": X["country"], "y": y})
        .pivot_table(index="prior", columns="country", values="y", aggfunc="mean"))
RESULTS["multiplicative"] = {"cost": mult.round(0).to_dict(), "ratio": (mult / mult.iloc[0]).round(2).to_dict()}
display(mult.round(0)); (mult / mult.iloc[0]).round(2)
""")

code("""
cv = KFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
folds = list(cv.split(X))

def rmse(a, b): return float(np.sqrt(mean_squared_error(a, b)))

def run_cv(make_model, X=X, y=y, keep=False):
    oof = np.zeros(len(y)); rows = []; fitted = []
    for k, (tr, te) in enumerate(folds):
        m = make_model().fit(X.iloc[tr], y[tr])
        p_tr, p_te = m.predict(X.iloc[tr]), m.predict(X.iloc[te])
        oof[te] = p_te
        rows.append({"fold": k + 1, "rmse": rmse(y[te], p_te), "mae": mean_absolute_error(y[te], p_te),
                     "r2": r2_score(y[te], p_te), "train_rmse": rmse(y[tr], p_tr)})
        if keep: fitted.append(m)
    return oof, pd.DataFrame(rows), fitted

baseline = lambda: Pipeline([("prep", make_preprocessor(True, RAW_NUMERIC, [c for c in CATEGORIES if c != "gender"])), ("model", LinearRegression())])
const_oof = np.zeros(len(y))
for tr, te in folds: const_oof[te] = y[tr].mean()
base_oof, base_folds, _ = run_cv(baseline)
enet_oof, enet_folds, enet_models = run_cv(make_elastic_net, keep=True)
# Reference: an additive Elastic Net, without the pairwise products (it uses the ready-made category pairs instead)
additive = lambda: Pipeline([("prep", make_preprocessor(True)), ("model", ElasticNetCV(l1_ratio=[0.5, 0.9, 1.0], alphas=20,
                             cv=KFold(3, shuffle=True, random_state=RANDOM_STATE), max_iter=3000, n_jobs=4))])
add_oof, add_folds, _ = run_cv(additive)
print("constant RMSE", rmse(y, const_oof), "| baseline RMSE", base_folds.rmse.mean(),
      "| additive Elastic Net", add_folds.rmse.mean(), "| Elastic Net with interactions", enet_folds.rmse.mean())
pd.DataFrame({"alpha": [m[-1].alpha_ for m in enet_models], "l1_ratio": [m[-1].l1_ratio_ for m in enet_models]}).T.round(3)
""")

# ---------------------------------------------------------------------------
md("""
## 7. Complexity curve: when does the forest start memorizing noise?

This section comes before section 6 because the comparison between the models needs the leaf size chosen here.

Only `min_samples_leaf` changes. The 300 trees, `max_features=0.33`, the pipeline and the folds stay the same. The training RMSE is measured on the drivers the forest was trained on, and the CV RMSE on the fold that was left out.
""")

code("""
LEAVES = [1, 5, 20, 60, 200, 500]
curve, rf_oofs, rf_fold_tables = [], {}, {}
for leaf in LEAVES:
    oof, ft, _ = run_cv(lambda: make_random_forest(min_samples_leaf=leaf))
    rf_oofs[leaf], rf_fold_tables[leaf] = oof, ft
    curve.append({"min_samples_leaf": leaf, "train_rmse": ft.train_rmse.mean(), "cv_rmse": ft.rmse.mean(),
                  "cv_rmse_std": ft.rmse.std(), "gap": ft.rmse.mean() - ft.train_rmse.mean()})
curve = pd.DataFrame(curve)
const_rmse = np.mean([rmse(y[te], np.full(len(te), y[tr].mean())) for tr, te in folds])
BEST_LEAF = int(curve.loc[curve.cv_rmse.idxmin(), "min_samples_leaf"])
RESULTS["complexity_curve"] = curve.round(1).to_dict(orient="records"); RESULTS["best_leaf"] = BEST_LEAF
RESULTS["const_rmse"] = float(const_rmse)
curve.round(1)
""")

code("""
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.plot(curve.min_samples_leaf, curve.train_rmse, marker="o", ms=8, color=BLUE, mec="white", mew=2, label="training RMSE")
ax.plot(curve.min_samples_leaf, curve.cv_rmse, marker="o", ms=8, color=ORANGE, mec="white", mew=2, label="10-fold CV RMSE")
ax.fill_between(curve.min_samples_leaf, curve.cv_rmse - curve.cv_rmse_std, curve.cv_rmse + curve.cv_rmse_std, color=ORANGE, alpha=0.12, lw=0)
ax.axhline(const_rmse, color=INK2, ls="--", lw=1.2); ax.text(1, const_rmse + 60, f"predict the average for everyone: ₪{const_rmse:,.0f}", color=INK2, fontsize=9)
b = curve.set_index("min_samples_leaf").loc[BEST_LEAF]
ax.annotate(f"best CV: leaf={BEST_LEAF}, ₪{b.cv_rmse:,.0f}", xy=(BEST_LEAF, b.cv_rmse), xytext=(1.05, b.cv_rmse - 1100),
            color=INK, fontsize=9, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.set_xscale("log"); ax.set_xticks(LEAVES, [str(v) for v in LEAVES])
ax.set_xlabel("min_samples_leaf (log scale)  ← more complex      simpler →"); ax.set_ylabel("RMSE (₪)")
ax.yaxis.set_major_formatter(shekel); ax.set_title("Random Forest complexity curve")
ax.legend(loc="lower right")
plt.tight_layout(); plt.savefig(f"{FIG}/complexity_curve.png"); plt.show()
""")

note("complexity")

# ---------------------------------------------------------------------------
md("""
## 5 (continued). Model comparison
""")

code("""
rf_oof, rf_folds = rf_oofs[BEST_LEAF], rf_fold_tables[BEST_LEAF]
const_folds = pd.DataFrame([{"rmse": rmse(y[te], const_oof[te]), "mae": mean_absolute_error(y[te], const_oof[te]),
                             "r2": r2_score(y[te], const_oof[te])} for _, te in folds])
summary = []
for name, ft in [("Constant (mean)", const_folds), ("Baseline linear", base_folds),
                 ("Additive Elastic Net (no interactions)", add_folds), ("Elastic Net", enet_folds), (f"Random Forest (leaf={BEST_LEAF})", rf_folds)]:
    for metric in ["rmse", "mae", "r2"]:
        summary.append({"model": name, "metric": metric.upper(), "mean": ft[metric].mean(), "std": ft[metric].std(),
                        "median": ft[metric].median(), "min": ft[metric].min(), "max": ft[metric].max()})
summary = pd.DataFrame(summary)
RESULTS["cv_summary"] = summary.round(4).to_dict(orient="records")
RESULTS["fold_rmse"] = {"Elastic Net": enet_folds.rmse.round(1).tolist(), "Random Forest": rf_folds.rmse.round(1).tolist()}
summary.pivot(index="model", columns="metric", values=["mean", "std", "median"]).round(3)
""")

code("""
# Paired comparisons: both models (and both leaf sizes) are scored on the same folds, so compare per fold.
from scipy.stats import binomtest
def paired(a, b):  # a, b: per-fold RMSE; positive diff = a is worse
    d = np.asarray(a) - np.asarray(b)
    wins = int((d < 0).sum())
    return {"mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)), "a_wins": wins,
            "sign_test_p": float(binomtest(wins, len(d)).pvalue), "diffs": d.round(1).tolist()}
RESULTS["paired"] = {"enet_vs_rf": paired(enet_folds.rmse, rf_folds.rmse),
                     "leaf5_vs_leaf20": paired(rf_fold_tables[5].rmse, rf_fold_tables[20].rmse)}
# How predictable is a single year? Zero-claim share among the drivers the Elastic Net rates riskiest.
top10, top1 = enet_oof >= np.quantile(enet_oof, 0.9), enet_oof >= np.quantile(enet_oof, 0.99)
RESULTS["oof_checks"] = {"top10_zero_rate": float((y[top10] == 0).mean()), "top1_zero_rate": float((y[top1] == 0).mean()),
                         "negative_pred_share": float((enet_oof < 0).mean()), "min_pred": float(enet_oof.min())}
RESULTS["paired"], RESULTS["oof_checks"]
""")

code("""
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
for a, metric, label in zip(ax, ["rmse", "mae", "r2"], ["RMSE (₪)", "MAE (₪)", "R²"]):
    for i, (name, ft, c) in enumerate([("Elastic Net", enet_folds, BLUE), ("Random Forest", rf_folds, ORANGE)]):
        a.scatter(np.full(10, i) + np.linspace(-0.12, 0.12, 10), ft[metric], color=c, s=36, edgecolor="white", linewidth=1.5, zorder=3)
        a.hlines(ft[metric].median(), i - 0.25, i + 0.25, color=INK, lw=2)
    for k in range(10):
        a.plot([0 + np.linspace(-0.12, 0.12, 10)[k], 1 + np.linspace(-0.12, 0.12, 10)[k]],
               [enet_folds[metric][k], rf_folds[metric][k]], color=GRID, lw=1, zorder=1)
    a.set_xticks([0, 1], ["Elastic Net", "Random Forest"]); a.set_title(label); a.set_xlim(-0.5, 1.5)
fig.suptitle("Per-fold scores (dots = folds, bar = median, grey lines pair the same fold)", color=INK2, fontsize=10)
plt.tight_layout(); plt.savefig(f"{FIG}/fold_scores.png"); plt.show()
""")

note("models")

# ---------------------------------------------------------------------------
md("""
## 6. What the Elastic Net says about age

Here I fit the final Elastic Net on all 45,000 rows. This is the model saved as `model.pkl`.

Age enters the model through several columns, such as `driver_age`, `age_band`, `license_years` and `new_driver`, and through their products with other columns. No single coefficient is "the age effect", so I look at it in two ways:
* The largest age-related coefficients.
* The average prediction if every driver were a given age, with everything else unchanged. License years are limited to age − 16. I repeat this for sports-car owners and for small-car owners.
""")

code("""
final_enet = make_elastic_net().fit(X, y)
prep, enet = final_enet.named_steps["prep"], final_enet.named_steps["model"]
names = pd.Index(prep.get_feature_names_out()).str.replace("num__|cat__", "", regex=True).str.replace(" ", " × ")
coef = pd.Series(enet.coef_, index=names)
RESULTS["final_enet"] = {"alpha": float(enet.alpha_), "l1_ratio": float(enet.l1_ratio_),
                         "n_features": int(len(coef)), "n_nonzero": int((coef != 0).sum()),
                         "n_inputs_before_pairs": int(len(prep.named_steps["base"].get_feature_names_out())),
                         "n_iter": int(enet.n_iter_), "max_iter": int(enet.max_iter)}
assert enet.n_iter_ < enet.max_iter, "final Elastic Net did not converge"

AGE_PAT = "driver_age|age_band|experience_ratio|young_x_night|new_driver|license_years"
is_age = names.str.contains(AGE_PAT)
age_main = coef[is_age & ~names.str.contains("×") & (coef != 0)].sort_values(key=np.abs, ascending=False)
age_inter = coef[is_age & names.str.contains("×") & (coef != 0)].sort_values(key=np.abs, ascending=False).head(12)
RESULTS["age_coefs_main"] = age_main.round(1).to_dict()
RESULTS["age_coefs_inter"] = age_inter.round(1).to_dict()
print(RESULTS["final_enet"])
display(age_main.round(0).to_frame("main effect (₪ per SD / category)"))
age_inter.round(0).to_frame("largest age interactions (₪ per SD of the product)")
""")

code("""
pd_ages = np.arange(18, 91)
def age_curve(rows):
    out = []
    for a in pd_ages:
        s = rows.copy(); s["driver_age"] = a; s["license_years"] = np.minimum(s["license_years"], max(a - 16, 0))
        out.append(final_enet.predict(prepare_data(s)).mean())
    return np.array(out)
sample = raw.sample(4000, random_state=RANDOM_STATE)
pd_curve = age_curve(sample)
veh = prepare_data(raw)["vehicle_type"]
pd_sports = age_curve(raw[veh == "sports"].sample(800, random_state=RANDOM_STATE))
pd_small = age_curve(raw[veh == "small"].sample(800, random_state=RANDOM_STATE))
keep = (18, 21, 25, 30, 40, 50, 60, 70, 80, 90)
RESULTS["enet_age_effect"] = {int(a): float(v) for a, v in zip(pd_ages, pd_curve) if a in keep}
RESULTS["enet_age_effect_sports"] = {int(a): float(v) for a, v in zip(pd_ages, pd_sports) if a in keep}
RESULTS["enet_age_effect_small"] = {int(a): float(v) for a, v in zip(pd_ages, pd_small) if a in keep}

fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.1, 1]})
ax[0].plot(pd_ages, pd_curve, color=BLUE, label="Elastic Net: all drivers, if everyone were this age")
ax[0].scatter(by_age.index, by_age["mean"], s=10, color=INK2, alpha=0.5, label="observed average at that age")
ax[0].plot(ages[18:91], trend[18:91], color=INK2, ls="--", lw=1.2, label="one-variable straight line (Figure 1)")
ax[0].set_ylim(0, 9000); ax[0].yaxis.set_major_formatter(shekel); ax[0].set_xlabel("driver age"); ax[0].set_ylabel("average predicted annual cost")
ax[0].set_title("Age effect learned by the Elastic Net"); ax[0].legend(fontsize=8, loc="upper right")
ax[1].plot(pd_ages, pd_sports, color=ORANGE, label="sports-car owners")
ax[1].plot(pd_ages, pd_curve, color=BLUE, label="all drivers")
ax[1].plot(pd_ages, pd_small, color=AQUA, label="small-car owners")
ax[1].yaxis.set_major_formatter(shekel); ax[1].set_xlabel("driver age"); ax[1].set_ylabel("average predicted annual cost"); ax[1].set_ylim(bottom=0)
ax[1].set_title("Age matters most for powerful cars"); ax[1].legend(fontsize=8, loc="upper right")
plt.tight_layout(); plt.savefig(f"{FIG}/enet_age_effect.png"); plt.show()
pd.DataFrame({"all": RESULTS["enet_age_effect"], "sports": RESULTS["enet_age_effect_sports"], "small": RESULTS["enet_age_effect_small"]}).round(0)
""")

note("enet_age")

# ---------------------------------------------------------------------------
md("""
## 8. Error analysis

### 8.1 The 20 largest errors

These are the 10 largest over-predictions and the 10 largest under-predictions of the better model. Each driver is predicted by the model trained on the 9 folds that do not contain that driver. "Over" means the model predicted too much, and "under" means it predicted too little.

The table also shows `claim_count` and `at_fault`. They are known only after the year ends, so I use them only to explain the errors and never as model inputs.
""")

code("""
best_name = "Random Forest" if rf_folds.rmse.mean() < enet_folds.rmse.mean() else "Elastic Net"
best_oof = rf_oof if best_name == "Random Forest" else enet_oof
other_name, other_oof = ("Elastic Net", enet_oof) if best_name == "Random Forest" else ("Random Forest", rf_oof)
print("better model:", best_name)

show = ["driver_age", "gender", "country", "vehicle_type", "usage_type", "engine_hp", "vehicle_value", "license_years",
        "prior_claims_5y", "violations_3y", "annual_km_estimated", "pct_night_driving", "claim_count", "at_fault"]
err = df.assign(pred=best_oof, other_pred=other_oof, resid=best_oof - y)
over = err.nlargest(10, "resid"); under = err.nsmallest(10, "resid")
outliers = pd.concat([over.assign(kind="over"), under.assign(kind="under")])
RESULTS["outliers"] = outliers[["kind", "pred", "other_pred", TARGET] + show].round(0).reset_index().to_dict(orient="records")
outliers[["kind", "pred", "other_pred", TARGET] + show].round(0)
""")

code("""
def share(frame, col): return frame[col].value_counts(normalize=True)
pattern_rows = []
for col in ["country", "vehicle_type", "usage_type"]:
    base = share(err, col)
    for kind, fr in [("over", over), ("under", under)]:
        s = share(fr, col)
        top = s.idxmax()
        pattern_rows.append({"column": col, "group": kind, "most common": top, "share in outliers": s.max(),
                             "share in all drivers": base.get(top, 0)})
pat = pd.DataFrame(pattern_rows)
numeric_cmp = pd.DataFrame({
    "all drivers": err[["driver_age", "engine_hp", "prior_claims_5y", "violations_3y", "claim_count", TARGET]].median(),
    "over-predicted (median)": over[["driver_age", "engine_hp", "prior_claims_5y", "violations_3y", "claim_count", TARGET]].median(),
    "under-predicted (median)": under[["driver_age", "engine_hp", "prior_claims_5y", "violations_3y", "claim_count", TARGET]].median(),
})
RESULTS["outlier_patterns"] = pat.round(3).to_dict(orient="records")
RESULTS["outlier_numeric"] = numeric_cmp.round(1).reset_index().to_dict(orient="records")
display(pat.round(3)); numeric_cmp.round(1)
""")

note("outliers")

md("""
### 8.2 Comparing the two models

Here I find the 20 largest errors of the Random Forest in the same way and check how many of them are the same drivers.
""")

code("""
err_o = df.assign(resid=other_oof - y)
o_over = err_o.nlargest(10, "resid"); o_under = err_o.nsmallest(10, "resid")
best_set, other_set = set(outliers.index), set(o_over.index) | set(o_under.index)
overlap = best_set & other_set
cmp = pd.DataFrame({
    f"{best_name} outliers: |error| {best_name}": [np.abs(best_oof - y)[list(best_set)].mean()],
    f"{best_name} outliers: |error| {other_name}": [np.abs(other_oof - y)[list(best_set)].mean()],
    f"{other_name} outliers: |error| {other_name}": [np.abs(other_oof - y)[list(other_set)].mean()],
    f"{other_name} outliers: |error| {best_name}": [np.abs(best_oof - y)[list(other_set)].mean()],
}).T.round(0)
RESULTS["outlier_overlap"] = {"n_overlap": len(overlap), "overlap_under": len(set(under.index) & set(o_under.index)),
                              "overlap_over": len(set(over.index) & set(o_over.index)),
                              "other_over_top": o_over[["driver_age", "country", "vehicle_type", "usage_type", "engine_hp", "vehicle_value", TARGET]].assign(pred=other_oof[o_over.index]).round(0).to_dict(orient="records")}
print("overlap:", RESULTS["outlier_overlap"]["n_overlap"], "of 20 | under:", RESULTS["outlier_overlap"]["overlap_under"], "| over:", RESULTS["outlier_overlap"]["overlap_over"])
display(cmp)
o_over.assign(pred=other_oof[o_over.index])[["pred", TARGET] + show[:9]].round(0)
""")

note("compare")

md("""
### 8.3 Flagging expensive drivers (> 10,000 NIS)

The rule is to flag a driver if the predicted cost is above a threshold. To choose the threshold, I try 7 values on the out-of-fold predictions and compare their precision and recall.
""")

code("""
expensive = y > 10_000
rule_rows = []
for t in [3000, 4000, 5000, 6000, 7000, 8000, 10000]:
    for name, p in [(best_name, best_oof), (other_name, other_oof)]:
        flag = p > t
        rule_rows.append({"model": name, "threshold": t, "flagged_%": flag.mean() * 100,
                          "precision": precision_score(expensive, flag, zero_division=0),
                          "recall": recall_score(expensive, flag, zero_division=0)})
rules = pd.DataFrame(rule_rows)
rules["f1"] = 2 * rules.precision * rules.recall / (rules.precision + rules.recall)
RESULTS["flag_rules"] = rules.round(3).to_dict(orient="records")
RESULTS["base_rate_expensive"] = float(expensive.mean())
rules.round(3)
""")

code("""
fig, ax = plt.subplots(figsize=(4.4, 4.6))   # sized for half a page width in the report
for name, c in [(best_name, ORANGE), (other_name, BLUE)]:
    r = rules[rules.model == name]
    ax.plot(r.recall, r.precision, marker="o", ms=7, color=c, mec="white", mew=1.5, label=name)
    for _, row in r.iterrows():
        if name == best_name: ax.annotate(f"₪{row.threshold/1000:.0f}k", (row.recall, row.precision), xytext=(4, 5), textcoords="offset points", fontsize=9, color=INK2)
ax.axhline(expensive.mean(), color=INK2, ls="--", lw=1)
ax.text(0.02, expensive.mean() - 0.007, f"random flagging: precision {expensive.mean():.0%}", transform=ax.get_yaxis_transform(), va="top", color=INK2, fontsize=9)
ax.set_xlabel("recall (share of expensive drivers caught)"); ax.set_ylabel("precision (share of flags that are right)")
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1)); ax.yaxis.set_major_formatter(mtick.PercentFormatter(1))
ax.set_xlim(0.23, 0.92); ax.set_ylim(0.05, 0.56)
fig.suptitle("Expensive-driver flag: precision vs recall by threshold", fontsize=10, fontweight="bold", color=INK); ax.legend()
plt.tight_layout(); plt.savefig(f"{FIG}/flag_rule.png"); plt.show()
""")

note("flag")

# ---------------------------------------------------------------------------
md("""
## 9. Fairness: is the model equally accurate for everyone?

I compare the out-of-fold errors across groups of drivers, called slices. Some groups cost much more than others, so next to RMSE and MAE I also show the RMSE relative to the overall RMSE, and the bias, which is the mean prediction minus the mean actual cost.
""")

code("""
age_group = pd.cut(df["driver_age"], [0, 24, 64, 200], labels=["18-24", "25-64", "65+"]).astype(str)
gender_clean = prepare_data(raw)["gender"]
slices = {"gender": gender_clean, "age group": age_group, "country": df["country"],
          "vehicle type": df["vehicle_type"], "km reported": np.where(X["km_missing"] == 1, "not reported", "reported")}

def slice_table(pred, model):
    overall_rmse, overall_mae = rmse(y, pred), mean_absolute_error(y, pred)
    rows = []
    for sname, key in slices.items():
        for g in pd.Series(key).dropna().unique():
            m = np.asarray(key == g)
            rows.append({"model": model, "slice": sname, "group": g, "n": int(m.sum()), "mean_cost": y[m].mean(),
                         "RMSE": rmse(y[m], pred[m]), "MAE": mean_absolute_error(y[m], pred[m]),
                         "RMSE_vs_overall_%": (rmse(y[m], pred[m]) / overall_rmse - 1) * 100,
                         "MAE_vs_overall_%": (mean_absolute_error(y[m], pred[m]) / overall_mae - 1) * 100,
                         "bias": pred[m].mean() - y[m].mean()})
    return pd.DataFrame(rows)

fair = pd.concat([slice_table(enet_oof, "Elastic Net"), slice_table(rf_oof, "Random Forest")])
RESULTS["fairness"] = fair.round(1).to_dict(orient="records")
fair[fair.model == best_name].round(1)
""")

code("""
fb = fair[(fair.model == best_name)].copy()
fb["label"] = fb["slice"] + ": " + fb["group"].astype(str)
fb = fb.sort_values(["slice", "RMSE_vs_overall_%"])
fig, ax = plt.subplots(figsize=(5.6, 5.6))   # sized for half a page width in the report
cols = [ORANGE if v > 0 else BLUE for v in fb["RMSE_vs_overall_%"]]
ax.barh(fb["label"], fb["RMSE_vs_overall_%"], color=cols, height=0.65)
ax.axvline(0, color=AXIS, lw=1)
# labels go to the right of the bar (right of zero for negative bars), away from the slice names
for i, (v, n) in enumerate(zip(fb["RMSE_vs_overall_%"], fb["n"])):
    ax.text(max(v, 0) + 3, i, f"{v:+.0f}%  (n={n:,})", va="center", ha="left", fontsize=8.5, color=INK2,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
ax.xaxis.set_major_locator(mtick.MultipleLocator(50)); ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0)); ax.tick_params(axis="y", labelsize=9)
ax.grid(axis="y", visible=False); ax.margins(y=0.01)
ax.set_xlabel(f"RMSE of slice vs overall RMSE ({best_name}, out-of-fold)")
ax.set_title("Where is the model less accurate?"); ax.set_xlim(fb["RMSE_vs_overall_%"].min() - 8, fb["RMSE_vs_overall_%"].max() + 72)
plt.tight_layout(); plt.savefig(f"{FIG}/fairness.png"); plt.show()
""")

code("""
# Gender is not a model input. Would it help? Re-run the same nested CV with gender added back to the Elastic Net.
from pipelines import ENET_CATEGORICAL
no_g = enet_oof
with_g, with_g_folds, _ = run_cv(lambda: make_elastic_net(categorical=ENET_CATEGORICAL + ["gender"]))
RESULTS["gender_ablation"] = {"rmse_with": rmse(y, with_g), "rmse_without": rmse(y, no_g),
                              "fold_rmse_with_mean": float(with_g_folds.rmse.mean()), "fold_rmse_without_mean": float(enet_folds.rmse.mean())}
# Missingness: is it predictive, and is it concentrated somewhere?
miss = pd.DataFrame({"km_missing_rate": X.groupby(df["country"])["km_missing"].mean(),
                     "prior_claims_missing_rate": X.groupby(df["country"])["prior_claims_missing"].mean()})
RESULTS["missingness"] = {
    "cost_km_missing": float(y[X.km_missing == 1].mean()), "cost_km_reported": float(y[X.km_missing == 0].mean()),
    "cost_prior_missing": float(y[X.prior_claims_missing == 1].mean()), "cost_prior_present": float(y[X.prior_claims_missing == 0].mean()),
    "by_country": miss.round(3).to_dict()}
print(RESULTS["gender_ablation"]); miss.round(3).T
""")

note("fairness")

# ---------------------------------------------------------------------------
md("""
## 10. Saving the model and testing it

`model.pkl` is the Elastic Net pipeline fitted on all 45,000 rows. It contains only scikit-learn objects, so it can be loaded without my code.

To check that it works on a test file, I save the model, load it back and predict on 500 rows without the target. I also try a single row and the broken rows from section 4.
""")

code("""
joblib.dump(final_enet, "model.pkl")
model = joblib.load("model.pkl")

df_test = df.drop(columns=[TARGET]).sample(500, random_state=RANDOM_STATE)
df_test.to_csv("reports/_test_sim.csv", index=False)
df_test = pd.read_csv("reports/_test_sim.csv"); os.remove("reports/_test_sim.csv")
X_test = prepare_data(df_test)
y_pred = model.predict(X_test)
assert np.isfinite(y_pred).all() and len(y_pred) == 500
print("500 rows OK | single row:", model.predict(prepare_data(df_test.iloc[[0]])).round(0),
      "| broken rows:", model.predict(weird_X).round(0))

RESULTS["final_rf_leaf"] = BEST_LEAF
with open("reports/results.json", "w", encoding="utf8") as f:
    json.dump(RESULTS, f, indent=1, default=float)
""")

note("conclusion")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, ROOT / "notebook.ipynb")
print("wrote", len(cells), "cells")
