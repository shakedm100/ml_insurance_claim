# Motor-insurance claim-cost prediction

Predicts `annual_claim_cost` (₪) for a new motor-insurance customer at the start of the policy year,
using only fields known when the contract is signed. Course final project (Machine Learning).

## Deliverables

| File | Content |
|---|---|
| `notebook.ipynb` | Full analysis: data cleaning, leakage check, exploration for management, `prepare_data`, Elastic Net and Random Forest with 10-fold CV, complexity curve, error analysis, fairness analysis |
| `model.pkl` | The trained **Elastic Net** pipeline (preprocessing + model), fitted on all 45,000 rows |
| `report.pdf` | The written report (8 pages + appendices) |
| `report.docx` | Editable Word copy of the report (same text and numbers) |
| `src/prepare.py` | `prepare_data(df)`: raw `dataset.csv`-shaped DataFrame → model features. Also written by the notebook via `%%writefile` |
| `src/pipelines.py` | The sklearn pipelines (imputation, scaling, one-hot encoding, model) |
| `requirements.txt` | Library versions |

## Running

Python 3.12+ (the pinned numpy, scipy and scikit-learn versions need it; developed on 3.14).

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebook.ipynb
```

If another Python installation registers its own `python3` Jupyter kernel, nbconvert may pick that one up and fail with
`No module named 'sklearn'`. Register and use the venv's kernel first:

```powershell
.venv\Scripts\python -m ipykernel install --sys-prefix --name python3
$env:JUPYTER_PATH = "$PWD\.venv\share\jupyter"
```

A full run takes about 35 minutes on a 24-thread machine (nested CV for two Elastic Nets plus a gender ablation, and 6 × 10-fold forests for the
complexity curve). It regenerates `model.pkl`, `reports/figures/*.png` and `reports/results.json`.
The report is edited in `report.docx` and exported to `report.pdf` from Word. `tools/build_report.py` and `tools/build_report_docx.py` generated early drafts; running them overwrites the final report.

## Predicting on new data (test-time sequence)

```python
import sys, joblib, pandas as pd
sys.path.insert(0, "src")
from prepare import prepare_data

model = joblib.load("model.pkl")
df_test = pd.read_csv("test.csv")          # same columns as dataset.csv, without annual_claim_cost
X = prepare_data(df_test)
y_pred = model.predict(X)
```

`prepare_data` is deterministic and row-independent, so it works on one row or thousands. It tolerates missing values,
missing columns, unseen categories and dirty formats (`"22,000"`, `"Male"`, `999999` km), and caps numeric fields to the
training range so an absurd input cannot be extrapolated through the interaction terms.

## Model summary

* **Features:** 22 cleaned raw fields (15 numeric, 7 categorical) + 16 engineered features (missing-value flags, log transforms, ratios such as
  experience and claims rate, binned age, and categorical interactions such as country × vehicle type and age band × vehicle type).
  Post-period fields (`current_premium`, `claim_count`, `at_fault`, `days_to_settlement`, `police_report_filed`) and
  identifiers (`customer_id_hash`, `agent_code`) are excluded to prevent data leakage.
* **Elastic Net** (`model.pkl`): imputation + scaling + one-hot (67 columns; gender is not a model input), then **all pairwise products** of them
  (`PolynomialFeatures(2, interaction_only=True)`, 2,173 columns after dropping always-zero products), then `ElasticNetCV`
  with α and `l1_ratio` tuned by an inner 3-fold CV (nested inside the 10-fold evaluation). Selected `l1_ratio = 0.9`, α ≈ 13;
  1,596 non-zero coefficients. **10-fold CV RMSE ₪6,408**, MAE ₪3,423, R² 0.276.
  The products are there because claim cost is multiplicative (frequency × severity); without them the same model scores ₪6,598.
* **Random Forest** (comparison model): 300 trees, `min_samples_leaf = 5` (chosen with the complexity curve), `max_features = 0.33`.
  10-fold CV RMSE ₪6,467, MAE ₪3,449, R² 0.263.
* Reference points: predicting the mean gives RMSE ₪7,538, and plain linear regression on the raw fields gives ₪6,764.

`random_state = 42` is used everywhere.
