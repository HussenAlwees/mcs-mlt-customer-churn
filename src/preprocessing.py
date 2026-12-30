"""Shared preprocessing for the Telco churn project.

Used by the Logistic Regression, Decision Tree and Random Forest notebooks so
that all three models see the same split and the same feature handling.
"""
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CLEAN_CSV = ROOT / "data" / "processed" / "telco_clean.csv"
SPLIT_CSV = ROOT / "data" / "splits" / "split_assignment.csv"

RANDOM_STATE = 42
TARGET = "Churn"
ID_COL = "customerID"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_xy(path=CLEAN_CSV):
    """Return X (19 features, indexed by customerID) and y (1 = churned)."""
    # keep_default_na=False: "No" style labels must stay plain strings
    df = pd.read_csv(path, keep_default_na=False).set_index(ID_COL)
    X = df[FEATURES].copy()
    y = df[TARGET].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Unexpected label in the Churn column")
    return X, y.astype(int)


def split_data(X, y, random_state=RANDOM_STATE):
    """Stratified 70 / 15 / 15 split, returned as a dict."""
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.50, stratify=y_rest,
        random_state=random_state)
    return {"X_train": X_train, "y_train": y_train,
            "X_val": X_val, "y_val": y_val,
            "X_test": X_test, "y_test": y_test}


def save_split(splits, path=SPLIT_CSV):
    """Store which customer belongs to which subset."""
    parts = [pd.DataFrame({ID_COL: splits[f"X_{s}"].index, "split": s})
             for s in ("train", "val", "test")]
    out = pd.concat(parts, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out


def load_split(split_path=SPLIT_CSV, data_path=CLEAN_CSV):
    """Rebuild the agreed split from the saved file."""
    X, y = load_xy(data_path)
    assignment = pd.read_csv(split_path)
    result = {}
    for s in ("train", "val", "test"):
        ids = assignment.loc[assignment["split"] == s, ID_COL]
        result[f"X_{s}"], result[f"y_{s}"] = X.loc[ids], y.loc[ids]
    return result


def make_preprocessor():
    """Unfitted ColumnTransformer: scaling + one-hot encoding."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         CATEGORICAL_FEATURES),
    ])


def make_pipeline(model, imbalance="class_weight", random_state=RANDOM_STATE):
    """Preprocessing + optional resampling + model, all unfitted.

    imbalance: "class_weight" (team default), "smote", "undersample" or "none".
    """
    steps = [("preprocess", make_preprocessor())]
    if imbalance == "class_weight":
        model.set_params(class_weight="balanced")
    elif imbalance == "smote":
        steps.append(("balance", SMOTE(random_state=random_state)))
    elif imbalance == "undersample":
        steps.append(("balance", RandomUnderSampler(random_state=random_state)))
    elif imbalance != "none":
        raise ValueError(f"Unknown imbalance strategy: {imbalance}")
    steps.append(("model", model))
    return Pipeline(steps)


def make_cv(random_state=RANDOM_STATE):
    """The 5 folds shared by every GridSearchCV in the project."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
