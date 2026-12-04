"""
GRIDiQ - Leakage-controlled model training with MLflow tracking.

Input lookup:
  1. <project>/Data/processed/F1_PowerBI_Master_Dataset.csv
  2. <project>/F1_PowerBI_Master_Dataset.csv
  3. <script folder>/F1_PowerBI_Master_Dataset.csv

Outputs:
  Data/predictions/F1_PowerBI_Holdout_Predictions.csv
  Reports/model_metrics.csv
  Models/points_finish_classifier.joblib
  Models/finish_position_regressor.joblib
  MLflow runs, metrics, model artifacts and registered model versions

Temporal split:
  Train <= 2018
  Validation 2019-2021 (classifier selected by validation ROC-AUC)
  Final test >= 2022 (used only for final reporting)

Important:
  The regression target finish_position_imputed codes DNF rows as 20.
  Weather/temperature/tyre inputs must be verified as pre-race values before
  describing this as a fully operational pre-race model.
"""
from pathlib import Path
import hashlib
import json
import warnings

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TRAIN_END = 2018
VALIDATION_START = 2019
VALIDATION_END = 2021
TEST_START = 2022
RANDOM_STATE = 42
EXPERIMENT_NAME = "GRIDiQ-F1-Model-Training"
CLASSIFIER_REGISTRY_NAME = "GRIDiQ_Points_Finish_Classifier"
REGRESSOR_REGISTRY_NAME = "GRIDiQ_Finish_Position_Regressor"

NUMERIC_FEATURES = [
    "grid_position", "quali_gap_to_pole_sec", "driver_age",
    "air_temp_c", "track_temp_c", "track_length_km",
]
CATEGORICAL_FEATURES = [
    "constructor_tier", "circuit_type", "weather", "primary_tire",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
IDENTIFIERS = [
    "race_id", "season", "round", "circuit_name", "driver_name", "constructor",
]


def find_project_root(script_dir: Path) -> Path:
    # This script lives in Src/, so its parent is the project root.
    return script_dir.parent if script_dir.name.lower() == "src" else script_dir


def find_dataset(root: Path, script_dir: Path) -> Path:
    candidates = [
        root / "Data" / "processed" / "F1_PowerBI_Master_Dataset.csv",
        root / "F1_PowerBI_Master_Dataset.csv",
        script_dir / "F1_PowerBI_Master_Dataset.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    searched = "\n".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "Could not find F1_PowerBI_Master_Dataset.csv. Checked:\n" + searched
    )


def configure_mlflow(root: Path) -> None:
    tracking_db = (root / "mlflow.db").resolve().as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db}")
    mlflow.set_experiment(EXPERIMENT_NAME)


def make_preprocessor():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])


def safe_roc_auc(y_true, probabilities):
    if pd.Series(y_true).nunique() < 2:
        return float("nan")
    return float(roc_auc_score(y_true, probabilities))


def dataset_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def log_metric_dict(metrics: dict) -> None:
    for key, value in metrics.items():
        if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value):
            mlflow.log_metric(key, float(value))


def main():
    script_dir = Path(__file__).resolve().parent
    root = find_project_root(script_dir)
    source = find_dataset(root, script_dir)

    configure_mlflow(root)
    tracking_uri = mlflow.get_tracking_uri()
    print(f"Project root: {root}")
    print(f"Dataset: {source}")
    print(f"MLflow tracking URI: {tracking_uri}")

    df = pd.read_csv(source)
    required = set(FEATURES + [
        "season", "points_finish", "finish_position_imputed",
    ])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    train = df[df["season"] <= TRAIN_END].copy()
    valid = df[df["season"].between(VALIDATION_START, VALIDATION_END)].copy()
    test = df[df["season"] >= TEST_START].copy()
    if min(len(train), len(valid), len(test)) == 0:
        raise ValueError("Train/validation/test split contains an empty partition.")

    print(f"Train: {len(train):,} rows (<= {TRAIN_END})")
    print(f"Validation: {len(valid):,} rows ({VALIDATION_START}-{VALIDATION_END})")
    print(f"Test: {len(test):,} rows (>= {TEST_START})")

    data_hash = dataset_sha256(source)
    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=1500, class_weight="balanced",
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=10, random_state=RANDOM_STATE,
            class_weight="balanced_subsample", n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.08, random_state=RANDOM_STATE,
        ),
    }

    validation_rows = []
    fitted_candidates = {}
    for name, estimator in candidates.items():
        with mlflow.start_run(run_name=f"validation-{name.lower().replace(' ', '-') }") as run:
            pipe = Pipeline([
                ("preprocess", make_preprocessor()),
                ("model", estimator),
            ])
            pipe.fit(train[FEATURES], train["points_finish"].astype(int))
            valid_prob = pipe.predict_proba(valid[FEATURES])[:, 1]
            valid_pred = pipe.predict(valid[FEATURES])
            metrics = {
                "accuracy": float(accuracy_score(valid["points_finish"], valid_pred)),
                "roc_auc": safe_roc_auc(valid["points_finish"], valid_prob),
                "precision": float(precision_score(valid["points_finish"], valid_pred, zero_division=0)),
                "recall": float(recall_score(valid["points_finish"], valid_pred, zero_division=0)),
                "f1": float(f1_score(valid["points_finish"], valid_pred, zero_division=0)),
            }
            mlflow.log_params({
                "task": "classification_validation",
                "candidate_model": name,
                "train_start_season": int(df["season"].min()),
                "train_end_season": TRAIN_END,
                "validation_start_season": VALIDATION_START,
                "validation_end_season": VALIDATION_END,
                "train_rows": len(train),
                "validation_rows": len(valid),
                "random_state": RANDOM_STATE,
                "features": json.dumps(FEATURES),
                "dataset_sha256": data_hash,
            })
            log_metric_dict(metrics)
            validation_rows.append({
                "task": "classification_validation",
                "model": name,
                **metrics,
                "mae": np.nan,
                "rmse": np.nan,
                "mlflow_run_id": run.info.run_id,
            })
            fitted_candidates[name] = estimator
            print(f"Logged validation run: {name} -> {metrics}")

    validation_metrics = pd.DataFrame(validation_rows)
    best_name = validation_metrics.sort_values(
        "roc_auc", ascending=False,
    ).iloc[0]["model"]
    print("\nValidation comparison:")
    print(validation_metrics[["model", "accuracy", "roc_auc", "precision", "recall", "f1"]].to_string(index=False))
    print(f"\nSelected classifier using validation ROC-AUC: {best_name}")

    # Refit selected classifier on train + validation; the final test is not used
    # for model selection or fitting.
    train_valid = pd.concat([train, valid]).sort_index()
    classifier = Pipeline([
        ("preprocess", make_preprocessor()),
        ("model", candidates[best_name]),
    ])
    classifier.fit(train_valid[FEATURES], train_valid["points_finish"].astype(int))

    test_prob = classifier.predict_proba(test[FEATURES])[:, 1]
    test_pred = classifier.predict(test[FEATURES])
    y_cls = test["points_finish"].astype(int)
    cls_metrics = {
        "task": "classification_final_test",
        "model": best_name,
        "accuracy": float(accuracy_score(y_cls, test_pred)),
        "roc_auc": safe_roc_auc(y_cls, test_prob),
        "precision": float(precision_score(y_cls, test_pred, zero_division=0)),
        "recall": float(recall_score(y_cls, test_pred, zero_division=0)),
        "f1": float(f1_score(y_cls, test_pred, zero_division=0)),
        "mae": np.nan,
        "rmse": np.nan,
    }

    # Regression target finish_position_imputed codes DNF rows as 20.
    regressor = Pipeline([
        ("preprocess", make_preprocessor()),
        ("model", RandomForestRegressor(
            n_estimators=150, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1,
        )),
    ])
    regressor.fit(
        train_valid[FEATURES],
        train_valid["finish_position_imputed"].astype(float),
    )
    actual_position = test["finish_position_imputed"].astype(float)
    position_pred = regressor.predict(test[FEATURES])
    reg_metrics = {
        "task": "regression_final_test",
        "model": "Random Forest Regressor",
        "accuracy": np.nan,
        "roc_auc": np.nan,
        "precision": np.nan,
        "recall": np.nan,
        "f1": np.nan,
        "mae": float(mean_absolute_error(actual_position, position_pred)),
        "rmse": float(np.sqrt(mean_squared_error(actual_position, position_pred))),
    }

    predictions_dir = root / "Data" / "predictions"
    reports_dir = root / "Reports"
    models_dir = root / "Models"
    for folder in (predictions_dir, reports_dir, models_dir):
        folder.mkdir(parents=True, exist_ok=True)

    output_columns = [c for c in IDENTIFIERS if c in test.columns]
    output = test[output_columns].copy()
    output["actual_points_finish"] = y_cls.to_numpy()
    output["predicted_points_probability"] = np.round(test_prob, 4)
    output["predicted_points_finish"] = test_pred.astype(int)
    output["actual_finish_position_imputed"] = actual_position.to_numpy()
    output["predicted_finish_position"] = np.round(position_pred, 2)
    output["position_prediction_error"] = np.round(actual_position.to_numpy() - position_pred, 2)
    predictions_path = predictions_dir / "F1_PowerBI_Holdout_Predictions.csv"
    output.to_csv(predictions_path, index=False)

    metrics = pd.concat([
        validation_metrics.drop(columns=["mlflow_run_id"], errors="ignore"),
        pd.DataFrame([cls_metrics, reg_metrics]),
    ], ignore_index=True)
    metrics_path = reports_dir / "model_metrics.csv"
    metrics.to_csv(metrics_path, index=False)

    classifier_path = models_dir / "points_finish_classifier.joblib"
    regressor_path = models_dir / "finish_position_regressor.joblib"
    joblib.dump(classifier, classifier_path)
    joblib.dump(regressor, regressor_path)

    # Final run: log selected models, final holdout metrics and supporting artifacts.
    with mlflow.start_run(run_name="final-selected-models") as final_run:
        mlflow.log_params({
            "selected_classifier": best_name,
            "regressor": "Random Forest Regressor",
            "train_end_season": TRAIN_END,
            "validation_seasons": f"{VALIDATION_START}-{VALIDATION_END}",
            "final_test_start_season": TEST_START,
            "train_rows": len(train),
            "validation_rows": len(valid),
            "test_rows": len(test),
            "random_state": RANDOM_STATE,
            "feature_columns": json.dumps(FEATURES),
            "numeric_features": json.dumps(NUMERIC_FEATURES),
            "categorical_features": json.dumps(CATEGORICAL_FEATURES),
            "dataset_sha256": data_hash,
            "regression_target_note": "finish_position_imputed; DNF rows coded as 20",
        })
        log_metric_dict({f"classifier_{k}": v for k, v in cls_metrics.items() if k not in ("task", "model")})
        log_metric_dict({f"regressor_{k}": v for k, v in reg_metrics.items() if k not in ("task", "model")})
        mlflow.log_artifact(str(predictions_path), artifact_path="holdout")
        mlflow.log_artifact(str(metrics_path), artifact_path="metrics")
        mlflow.log_artifact(str(source), artifact_path="data_provenance")

        # Log the fitted models with input signatures for reproducible serving.
        sample = train_valid[FEATURES].head(5)
        classifier_signature = infer_signature(sample, classifier.predict(sample))
        regressor_signature = infer_signature(sample, regressor.predict(sample))
        mlflow.sklearn.log_model(
            sk_model=classifier,
            name="points_finish_classifier",
            signature=classifier_signature,
            input_example=sample,
            registered_model_name=CLASSIFIER_REGISTRY_NAME,
        )
        mlflow.sklearn.log_model(
            sk_model=regressor,
            name="finish_position_regressor",
            signature=regressor_signature,
            input_example=sample,
            registered_model_name=REGRESSOR_REGISTRY_NAME,
        )

        cm = confusion_matrix(y_cls, test_pred)
        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay(confusion_matrix=cm).plot(ax=ax, colorbar=False)
        ax.set_title("Points-finish classifier — final temporal holdout")
        fig.tight_layout()
        confusion_path = reports_dir / "classification_confusion_matrix.png"
        fig.savefig(confusion_path, dpi=160)
        plt.close(fig)
        mlflow.log_artifact(str(confusion_path), artifact_path="evaluation")

        feature_path = reports_dir / "model_features.json"
        feature_path.write_text(json.dumps({
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "excluded_post_race_or_full_dataset_features": [
                "pit_stop_count", "avg_pit_duration_sec", "pit_efficiency_delta",
                "driver_circuit_avg_points", "constructor_dnf_rate",
            ],
        }, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(feature_path), artifact_path="model_card")

        print(f"\nFinal MLflow run ID: {final_run.info.run_id}")

    print("\nFinal test metrics:")
    print(pd.DataFrame([cls_metrics, reg_metrics]).to_string(index=False))
    print(f"\nSaved predictions: {predictions_path}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved models: {classifier_path} and {regressor_path}")
    print("\nMLflow tracking database: " + str(root / "mlflow.db"))
    print("Registered models: " + CLASSIFIER_REGISTRY_NAME + ", " + REGRESSOR_REGISTRY_NAME)
    print("\nStart the UI with: python -m mlflow ui --backend-store-uri sqlite:///" +
          (root / "mlflow.db").resolve().as_posix() + " --port 5000")


if __name__ == "__main__":
    main()
