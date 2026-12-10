"""Baseline for HW-Kaggle-Competition: multiclass Macro-F1 classification.

Expected files in the same directory as this script:
    train.csv
    test.csv
    sample_submission.csv

Install dependencies:
    pip install -r requirements.txt
Run:
    python baseline_catboost.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.optimize import differential_evolution
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "train.csv"
TEST_PATH = ROOT / "test.csv"
SAMPLE_SUBMISSION_PATH = ROOT / "sample_submission.csv"

ID_COL = "id"
TARGET_COL = "target"
CLASSES = np.array([0, 1, 2], dtype=int)
SEED = 42
N_SPLITS = 5
MISSING_CATEGORY = "__MISSING__"

# The feature exists in both train and test. Keep it for the first baseline,
# but make an ablation run with False to check that it is not a target proxy.
USE_JOURNEY_LENGTH = True

CAT_FEATURES = [
    "region_population_band",
    "settlement_population_band",
    "destination_region",
    "qualification",
    "schedule_option",
    "travel_method",
    "people_in_vehicle",
    "arrival_clock_raw",
    "arrival_hour_bucket",
    "birth_decade",
    "vehicles_available_cat",
    "density_score_cat",
]


# -----------------------------------------------------------------------------
# Data loading and feature engineering
# -----------------------------------------------------------------------------


def load_data(data_dir: Path = ROOT) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load competition files and perform basic schema checks."""
    train = pd.read_csv(data_dir / "train.csv", dtype={ID_COL: "string"})
    test = pd.read_csv(data_dir / "test.csv", dtype={ID_COL: "string"})
    sample = pd.read_csv(data_dir / "sample_submission.csv", dtype={ID_COL: "string"})

    required_train = {ID_COL, TARGET_COL}
    required_test = {ID_COL}
    if not required_train.issubset(train.columns):
        raise ValueError(f"train.csv must contain columns: {sorted(required_train)}")
    if not required_test.issubset(test.columns):
        raise ValueError(f"test.csv must contain column: {ID_COL}")
    if not {ID_COL, TARGET_COL}.issubset(sample.columns):
        raise ValueError("sample_submission.csv must contain exactly the id/target fields")
    if not train[ID_COL].is_unique or not test[ID_COL].is_unique:
        raise ValueError("The id column is expected to be unique in train and test")

    observed_classes = set(train[TARGET_COL].dropna().astype(int).unique())
    if observed_classes != set(CLASSES):
        raise ValueError(f"Unexpected target classes: {sorted(observed_classes)}")

    return train, test, sample


def _as_category(series: pd.Series) -> pd.Series:
    """CatBoost categorical columns must not contain NaN values."""
    return series.astype("string").fillna(MISSING_CATEGORY).astype(str)


def build_features(
    data: pd.DataFrame,
    *,
    use_journey_length: bool = USE_JOURNEY_LENGTH,
) -> pd.DataFrame:
    """Create deterministic row-wise features; no target statistics are used."""
    X = data.drop(columns=[ID_COL, TARGET_COL], errors="ignore").copy()

    # Numeric conversion is explicit so malformed values become NaN.
    numeric_base = [
        "journey_length",
        "vehicles_available",
        "birth_year_estimate",
        "residential_density_score",
    ]
    for col in numeric_base:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce")

    # Journey length: retain the raw scale and add a compressed scale.
    if "journey_length" in X.columns:
        journey = pd.to_numeric(X["journey_length"], errors="coerce")
        X["journey_length_missing"] = journey.isna().astype("int8")
        X["journey_length_log1p"] = np.log1p(journey.clip(lower=0))

    # Arrival time: cyclic features avoid treating 23:59 and 00:01 as far apart.
    if "arrival_clock" in X.columns:
        clock_raw = X["arrival_clock"].astype("string").str.strip()
        clock = pd.to_datetime(clock_raw, format="%H:%M", errors="coerce")
        minutes = clock.dt.hour * 60 + clock.dt.minute

        X["arrival_minutes"] = minutes.astype(float)
        angle = 2.0 * np.pi * X["arrival_minutes"] / 1440.0
        X["arrival_time_sin"] = np.sin(angle)
        X["arrival_time_cos"] = np.cos(angle)
        X["arrival_clock_missing"] = minutes.isna().astype("int8")

        X["arrival_clock_raw"] = _as_category(clock_raw)
        X["arrival_hour_bucket"] = (
            clock.dt.hour.astype("Int64").astype("string").fillna(MISSING_CATEGORY).astype(str)
        )
        X = X.drop(columns=["arrival_clock"])

    # Low-cardinality numeric columns can be useful both as numbers and categories.
    if "vehicles_available" in X.columns:
        X["vehicles_available_cat"] = (
            X["vehicles_available"].round().astype("Int64").astype("string")
            .fillna(MISSING_CATEGORY).astype(str)
        )

    if "residential_density_score" in X.columns:
        X["density_score_cat"] = (
            X["residential_density_score"].round().astype("Int64").astype("string")
            .fillna(MISSING_CATEGORY).astype(str)
        )
        X["density_score_missing"] = X["residential_density_score"].isna().astype("int8")

    # Occupancy is ordinal-looking (1, ..., 6+), but keep the original category too.
    if "people_in_vehicle" in X.columns:
        people = X["people_in_vehicle"].astype("string").str.strip()
        X["people_in_vehicle_missing"] = people.isna().astype("int8")
        X["people_in_vehicle"] = _as_category(people)
        people_numeric = people.str.replace("+", "", regex=False)
        X["people_in_vehicle_numeric"] = pd.to_numeric(people_numeric, errors="coerce")

    # Decade buckets are an additional representation, not a substitute for year.
    if "birth_year_estimate" in X.columns:
        birth_year = pd.to_numeric(X["birth_year_estimate"], errors="coerce")
        decade = (np.floor(birth_year / 10) * 10).astype("Int64")
        X["birth_decade"] = decade.astype("string").fillna(MISSING_CATEGORY).astype(str)

    if not use_journey_length:
        X = X.drop(
            columns=[
                col for col in (
                    "journey_length",
                    "journey_length_log1p",
                    "journey_length_missing",
                )
                if col in X.columns
            ]
        )

    # Normalize every categorical field and preserve missingness explicitly.
    cat_features = [col for col in CAT_FEATURES if col in X.columns]
    for col in cat_features:
        X[col] = _as_category(X[col])

    # Ensure engineered and source numeric fields are numeric.
    for col in X.columns:
        if col not in cat_features:
            X[col] = pd.to_numeric(X[col], errors="coerce")

    return X


# -----------------------------------------------------------------------------
# Metric optimization
# -----------------------------------------------------------------------------


def predict_with_multipliers(probabilities: np.ndarray, multipliers: np.ndarray) -> np.ndarray:
    """Apply class-specific score multipliers before argmax."""
    return (probabilities * multipliers.reshape(1, -1)).argmax(axis=1).astype(int)


def optimize_class_multipliers(
    y_true: np.ndarray,
    oof_probabilities: np.ndarray,
    *,
    seed: int = SEED,
) -> tuple[np.ndarray, float]:
    """Optimize two relative class multipliers for Macro F1.

    Multiplier for class 0 is fixed to 1 because a common scaling of all
    multipliers does not change argmax predictions.
    """

    def objective(log_weights: np.ndarray) -> float:
        multipliers = np.exp(np.array([0.0, log_weights[0], log_weights[1]]))
        predictions = predict_with_multipliers(oof_probabilities, multipliers)
        return -f1_score(
            y_true,
            predictions,
            labels=CLASSES,
            average="macro",
            zero_division=0,
        )

    result = differential_evolution(
        objective,
        bounds=[(-1.5, 1.5), (-1.5, 1.5)],
        seed=seed,
        maxiter=40,
        popsize=10,
        polish=False,
        workers=1,
        updating="immediate",
    )
    multipliers = np.exp(np.array([0.0, result.x[0], result.x[1]]))
    best_score = -float(result.fun)
    return multipliers, best_score


def align_probabilities(model: CatBoostClassifier, probabilities: np.ndarray) -> np.ndarray:
    """Align predict_proba columns to the fixed class order [0, 1, 2]."""
    aligned = np.zeros((probabilities.shape[0], len(CLASSES)), dtype=float)
    for source_col, class_label in enumerate(model.classes_):
        aligned[:, int(class_label)] = probabilities[:, source_col]
    return aligned


# -----------------------------------------------------------------------------
# Cross-validation and training
# -----------------------------------------------------------------------------


def train_catboost_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    X_test: pd.DataFrame,
    cat_features: Iterable[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Train 5 CatBoost models, returning OOF and averaged test probabilities."""
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_probabilities = np.zeros((len(X), len(CLASSES)), dtype=float)
    test_probabilities = np.zeros((len(X_test), len(CLASSES)), dtype=float)

    for fold, (train_idx, valid_idx) in enumerate(cv.split(X, y), start=1):
        model = CatBoostClassifier(
            loss_function="MultiClass",
            eval_metric="MultiClass",
            iterations=3500,
            learning_rate=0.04,
            depth=6,
            l2_leaf_reg=5.0,
            random_strength=0.5,
            random_seed=SEED + fold,
            verbose=250,
            allow_writing_files=False,
            thread_count=-1,
        )

        X_fold_train = X.iloc[train_idx]
        X_fold_valid = X.iloc[valid_idx]
        y_fold_train = y[train_idx]
        y_fold_valid = y[valid_idx]

        model.fit(
            X_fold_train,
            y_fold_train,
            cat_features=list(cat_features),
            eval_set=(X_fold_valid, y_fold_valid),
            early_stopping_rounds=200,
            use_best_model=True,
        )

        valid_raw = model.predict_proba(X_fold_valid)
        test_raw = model.predict_proba(X_test)
        oof_probabilities[valid_idx] = align_probabilities(model, valid_raw)
        test_probabilities += align_probabilities(model, test_raw) / N_SPLITS

        fold_predictions = oof_probabilities[valid_idx].argmax(axis=1)
        fold_score = f1_score(
            y_fold_valid,
            fold_predictions,
            labels=CLASSES,
            average="macro",
            zero_division=0,
        )
        print(
            f"Fold {fold}/{N_SPLITS} | "
            f"best_iteration={model.get_best_iteration()} | "
            f"Macro F1={fold_score:.5f}"
        )

    return oof_probabilities, test_probabilities


# -----------------------------------------------------------------------------
# Submission
# -----------------------------------------------------------------------------


def make_submission(
    test: pd.DataFrame,
    sample: pd.DataFrame,
    test_predictions: np.ndarray,
    output_path: Path = ROOT / "submission.csv",
) -> pd.DataFrame:
    """Populate sample_submission by id, preserving its exact row order."""
    prediction_by_id = pd.Series(test_predictions, index=test[ID_COL])
    submission = sample[[ID_COL]].copy()
    submission[TARGET_COL] = submission[ID_COL].map(prediction_by_id)

    if submission[TARGET_COL].isna().any():
        missing_ids = int(submission[TARGET_COL].isna().sum())
        raise ValueError(f"Could not match predictions for {missing_ids} sample IDs")

    submission[TARGET_COL] = submission[TARGET_COL].astype("int64")
    submission = submission[[ID_COL, TARGET_COL]]

    if len(submission) != len(test):
        raise ValueError("Submission row count does not match test.csv")
    if not set(submission[TARGET_COL].unique()).issubset(set(CLASSES)):
        raise ValueError("Submission contains labels outside [0, 1, 2]")

    submission.to_csv(output_path, index=False)
    print(f"Saved: {output_path} | shape={submission.shape}")
    return submission


def main() -> None:
    train, test, sample = load_data(ROOT)
    y = train[TARGET_COL].astype(int).to_numpy()

    X_train = build_features(train, use_journey_length=USE_JOURNEY_LENGTH)
    X_test = build_features(test, use_journey_length=USE_JOURNEY_LENGTH)

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Train/test feature columns or their order do not match")

    cat_features = [col for col in CAT_FEATURES if col in X_train.columns]
    print(f"Train shape: {X_train.shape}; test shape: {X_test.shape}")
    print(f"Categorical features ({len(cat_features)}): {cat_features}")
    print("Target distribution:")
    print(train[TARGET_COL].value_counts(normalize=True).sort_index().round(4))

    oof_probabilities, test_probabilities = train_catboost_cv(
        X_train,
        y,
        X_test,
        cat_features,
    )

    # Baseline decision rule: plain argmax.
    oof_argmax = oof_probabilities.argmax(axis=1)
    base_score = f1_score(
        y,
        oof_argmax,
        labels=CLASSES,
        average="macro",
        zero_division=0,
    )
    print(f"\nOOF Macro F1 (argmax): {base_score:.5f}")
    print(classification_report(y, oof_argmax, labels=CLASSES, zero_division=0))

    # Tune class multipliers on OOF probabilities to target Macro F1 directly.
    multipliers, tuned_oof_score = optimize_class_multipliers(y, oof_probabilities)
    print(f"Class multipliers [0, 1, 2]: {np.round(multipliers, 4)}")
    print(f"OOF Macro F1 (multiplied probabilities): {tuned_oof_score:.5f}")
    tuned_oof_predictions = predict_with_multipliers(oof_probabilities, multipliers)
    print(classification_report(y, tuned_oof_predictions, labels=CLASSES, zero_division=0))
    print("Confusion matrix (rows=true class, columns=predicted class):")
    print(confusion_matrix(y, tuned_oof_predictions, labels=CLASSES))

    # Note: the optimized OOF score is somewhat optimistic because the same
    # OOF labels were used to select the multipliers. Use nested CV or a
    # separate calibration split for an unbiased comparison of model variants.

    # Save OOF probabilities for later diagnostics / model blending.
    oof_output = pd.DataFrame(
        oof_probabilities,
        columns=[f"probability_{class_id}" for class_id in CLASSES],
    )
    oof_output.insert(0, ID_COL, train[ID_COL].astype(str).to_numpy())
    oof_output[TARGET_COL] = y
    oof_output.to_csv(ROOT / "oof_predictions.csv", index=False)

    test_predictions = predict_with_multipliers(test_probabilities, multipliers)
    make_submission(test, sample, test_predictions)


if __name__ == "__main__":
    main()
