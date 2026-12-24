"""The sklearn pipelines for the Elastic Net and the Random Forest.

Any preprocessing that learns from the data (imputing, scaling, one-hot encoding)
is a step inside the pipeline, so during cross-validation it is fitted on the
training folds only.

Everything here is a built-in sklearn class, so model.pkl can be loaded without this file.
"""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, ElasticNetCV
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from prepare import NUMERIC_FEATURES, CATEGORICAL_FEATURES, CATEGORIES

RANDOM_STATE = 42

# Gender is not a model input. I tested it and it didn't improve the models, and using it
# to price insurance is illegal in the EU. prepare_data still returns it so the fairness
# analysis can slice by it.
MODEL_CATEGORICAL = [c for c in CATEGORICAL_FEATURES if c != "gender"]

# Categorical columns given to the Elastic Net: the raw categories plus the age band.
# The ready-made crosses from prepare.py (country_x_vehicle etc.) are left out, because
# the pairwise products below already build every one of them.
ENET_CATEGORICAL = [c for c in CATEGORIES if c != "gender"] + ["age_band"]


def make_preprocessor(scale=True, numeric=NUMERIC_FEATURES, categorical=MODEL_CATEGORICAL):
    # Fill the gaps with the median (plus a 0/1 column saying it was missing), then optionally standardize.
    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))

    # Categories: blanks are filled with "missing". No category was blank in training, so
    # the encoder treats it like any unseen value: all zeros. Levels with fewer than
    # 20 rows are grouped together so we don't get columns that are almost always 0.
    categorical_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)),
    ]

    return ColumnTransformer(
    [
        ("num", Pipeline(numeric_steps), list(numeric)),
        ("cat", Pipeline(categorical_steps), list(categorical)),
    ])


def make_interaction_preprocessor(numeric=NUMERIC_FEATURES, categorical=ENET_CATEGORICAL):
    """The usual preprocessing, plus the product of every pair of columns.

    Claim cost behaves multiplicatively: each prior claim raises the cost by roughly
    the same percentage in every country, for example. A linear model can only
    capture that through terms like `prior_claims_5y x country_US`, so we give it
    all pairs and let the L1 penalty keep the useful ones.

    Two levels of the same category are never both 1, so their product is always 0.
    VarianceThreshold drops those empty columns.
    """
    return Pipeline(
    [
        ("base", make_preprocessor(True, numeric, categorical)),
        ("pairs", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
        ("drop_constant", VarianceThreshold(1e-4)),
        ("scale", StandardScaler()),
    ])


def make_elastic_net(numeric=NUMERIC_FEATURES, categorical=ENET_CATEGORICAL, alpha=None, l1_ratio=None):
    """By default alpha and l1_ratio are picked by a 3-fold CV on the training data.
    Pass both to skip the search and fit a plain ElasticNet with those values."""
    if alpha is None:
        model = ElasticNetCV(l1_ratio=[0.5, 0.75, 0.9, 1.0], alphas=20,
                             cv=KFold(3, shuffle=True, random_state=RANDOM_STATE),
                             max_iter=3000, n_jobs=4, random_state=RANDOM_STATE)
    else:
        model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=3000, random_state=RANDOM_STATE)

    return Pipeline([
        ("prep", make_interaction_preprocessor(numeric, categorical)),
        ("model", model),
    ])


def make_random_forest(min_samples_leaf=20, n_estimators=300, max_features=0.33):
    model = RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
                                  max_features=max_features, n_jobs=-1, random_state=RANDOM_STATE)
    return Pipeline([
        ("prep", make_preprocessor(scale=False)),
        ("model", model),
    ])
