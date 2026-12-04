from pathlib import Path
from typing import List

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware

# Project layout expected:
# F1-Analytics-Platform/
#   Models/points_finish_classifier.joblib
#   Models/finish_position_regressor.joblib
#   Src/api.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "Models"
CLASSIFIER_PATH = MODEL_DIR / "points_finish_classifier.joblib"
REGRESSOR_PATH = MODEL_DIR / "finish_position_regressor.joblib"

FEATURE_COLUMNS = [
    "grid_position",
    "quali_gap_to_pole_sec",
    "driver_age",
    "air_temp_c",
    "track_temp_c",
    "track_length_km",
    "constructor_tier",
    "circuit_type",
    "weather",
    "primary_tire",
]

app = FastAPI(
    title="F1 Analytics & Predictive Intelligence API",
    description=(
        "Pre-race prediction API for points-finish probability and estimated "
        "finishing position. Weather and temperature inputs should represent "
        "pre-race forecasts/estimates, and primary_tire should represent the "
        "planned starting compound."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
    "http://127.0.0.1:5500",
    "http://localhost:5500",
    "https://f1-analysis-1-frontend.onrender.com."
    ],
   
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

classifier = None
regressor = None


class RaceInput(BaseModel):
    grid_position: int = Field(ge=1, le=30, description="Starting grid position")
    quali_gap_to_pole_sec: float = Field(ge=0, le=300)
    driver_age: float = Field(ge=16, le=60)
    air_temp_c: float = Field(ge=-30, le=60, description="Pre-race forecast")
    track_temp_c: float = Field(ge=-30, le=100, description="Pre-race estimate")
    track_length_km: float = Field(gt=0, le=20)
    constructor_tier: str = Field(min_length=1, max_length=50)
    circuit_type: str = Field(min_length=1, max_length=50)
    weather: str = Field(min_length=1, max_length=50, description="Pre-race forecast")
    primary_tire: str = Field(min_length=1, max_length=50, description="Planned starting tyre compound")


class BatchRaceInput(BaseModel):
    drivers: List[RaceInput] = Field(min_length=1, max_length=30)


def load_models():
    global classifier, regressor
    missing = [str(p) for p in (CLASSIFIER_PATH, REGRESSOR_PATH) if not p.exists()]
    if missing:
        raise RuntimeError(
            "Model file(s) not found. Expected both files in the project's Models folder: "
            + ", ".join(missing)
        )
    classifier = joblib.load(CLASSIFIER_PATH)
    regressor = joblib.load(REGRESSOR_PATH)

    # Compatibility bridge: the classifier was serialized with a newer
    # scikit-learn release where LogisticRegression no longer stores
    # `multi_class`. Older scikit-learn releases (such as 1.6.x) still
    # access this attribute during prediction. Restore the legacy default.
    try:
        from sklearn.linear_model import LogisticRegression
        if hasattr(classifier, "named_steps"):
            for step in classifier.named_steps.values():
                if isinstance(step, LogisticRegression) and not hasattr(step, "multi_class"):
                    step.multi_class = "auto"
        elif isinstance(classifier, LogisticRegression) and not hasattr(classifier, "multi_class"):
            classifier.multi_class = "auto"
    except Exception as exc:
        raise RuntimeError(f"Could not apply LogisticRegression compatibility fix: {exc}") from exc


@app.on_event("startup")
def startup_event():
    load_models()


def make_feature_frame(inputs: List[RaceInput]) -> pd.DataFrame:
    # Keep the exact feature names and ordering used during model training.
    rows = [item.model_dump() for item in inputs]
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def predict_one(features: pd.DataFrame) -> dict:
    if classifier is None or regressor is None:
        raise HTTPException(status_code=503, detail="Models are not loaded.")
    try:
        points_probability = float(classifier.predict_proba(features)[0][1])
        points_prediction = int(classifier.predict(features)[0])
        finish_position = float(regressor.predict(features)[0])
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc

    return {
        "points_finish_probability": round(points_probability, 4),
        "predicted_points_finish": points_prediction,
        "estimated_finish_position": round(finish_position, 2),
    }


@app.get("/")
def root():
    return {
        "message": "F1 prediction API is running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "classifier_loaded": classifier is not None,
        "regressor_loaded": regressor is not None,
    }


@app.post("/predict")
def predict(race_input: RaceInput):
    features = make_feature_frame([race_input])
    return predict_one(features)


@app.post("/predict/batch")
def predict_batch(batch: BatchRaceInput):
    if classifier is None or regressor is None:
        raise HTTPException(status_code=503, detail="Models are not loaded.")
    features = make_feature_frame(batch.drivers)
    try:
        probabilities = classifier.predict_proba(features)[:, 1]
        points_predictions = classifier.predict(features)
        positions = regressor.predict(features)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Batch prediction failed: {exc}") from exc

    return {
        "predictions": [
            {
                "driver_number_in_request": i + 1,
                "points_finish_probability": round(float(probabilities[i]), 4),
                "predicted_points_finish": int(points_predictions[i]),
                "estimated_finish_position": round(float(positions[i]), 2),
            }
            for i in range(len(batch.drivers))
        ]
    }

# Register the what-if race scenario simulator endpoints.
from .simulator import router as simulator_router
app.include_router(simulator_router)
