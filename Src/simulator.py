"""What-if race scenario simulator for the F1 Analytics API.

This module reuses the already-loaded models and prediction functions in
Src/api.py. It does not load or train models itself.
"""

from typing import List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(tags=["Race Scenario Simulator"])


class RaceInput(BaseModel):
    grid_position: int = Field(ge=1, le=30)
    quali_gap_to_pole_sec: float = Field(ge=0, le=300)
    driver_age: float = Field(ge=16, le=60)
    air_temp_c: float = Field(ge=-30, le=60)
    track_temp_c: float = Field(ge=-30, le=100)
    track_length_km: float = Field(gt=0, le=20)
    constructor_tier: str = Field(min_length=1, max_length=50)
    circuit_type: str = Field(min_length=1, max_length=50)
    weather: str = Field(min_length=1, max_length=50)
    primary_tire: str = Field(min_length=1, max_length=50)


class NamedScenario(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    inputs: RaceInput


class SimulationRequest(BaseModel):
    baseline: RaceInput
    scenarios: List[NamedScenario] = Field(min_length=1, max_length=10)


def _predict(inputs: RaceInput) -> dict:
    # Import at request time to avoid circular-import problems when api.py
    # registers this router during application startup.
    from . import api

    frame = api.make_feature_frame([inputs])
    result = api.predict_one(frame)
    if not isinstance(result, dict):
        raise HTTPException(status_code=500, detail="Unexpected prediction response.")
    return result


@router.post("/simulate")
def simulate_scenarios(request: SimulationRequest):
    """Compare a baseline prediction with up to 10 modified scenarios."""
    baseline_result = _predict(request.baseline)
    comparisons = []

    for scenario in request.scenarios:
        scenario_result = _predict(scenario.inputs)
        comparisons.append(
            {
                "scenario": scenario.name,
                "prediction": scenario_result,
                "change_vs_baseline": {
                    "points_finish_probability": round(
                        scenario_result["points_finish_probability"]
                        - baseline_result["points_finish_probability"],
                        4,
                    ),
                    "estimated_finish_position": round(
                        scenario_result["estimated_finish_position"]
                        - baseline_result["estimated_finish_position"],
                        2,
                    ),
                },
            }
        )

    return {
        "baseline": baseline_result,
        "scenario_comparisons": comparisons,
        "interpretation": {
            "probability_change": "Positive means a higher predicted chance of scoring points.",
            "position_change": "Negative means a better (lower-numbered) estimated finishing position.",
            "note": "These are model-based what-if estimates, not guaranteed race outcomes.",
        },
    }
