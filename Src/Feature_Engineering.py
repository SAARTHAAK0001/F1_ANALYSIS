"""
F1 Analytics - Feature Engineering
Run after Preprocessing.py.

Input:
    final/F1_Preprocessed_Dataset.csv

Output:
    final/Cleaned_F1_Dataset.csv

Note:
The points mapping below applies the modern 25-18-15-... scoring scale to
all seasons for consistency with the original project notebook. It is a
simplified analytical scoring rule, not a historically exact reconstruction
of every F1 season's points regulations.
"""
from pathlib import Path
import numpy as np
import pandas as pd

def find_project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent):
        if (candidate / "final").exists():
            return candidate
    raise FileNotFoundError("Could not locate the project final/ folder.")

def main() -> None:
    root = find_project_root()
    source = root / "final" / "F1_Preprocessed_Dataset.csv"
    destination = root / "final" / "Cleaned_F1_Dataset.csv"

    if not source.exists():
        raise FileNotFoundError(
            "Missing F1_Preprocessed_Dataset.csv. Run Preprocessing.py first."
        )

    df = pd.read_csv(source)
    required = {
        "status", "finish_position", "grid_position", "season",
        "driver_birth_year", "avg_pit_duration_sec", "constructor",
        "driver_name", "circuit_name", "track_temp_c", "air_temp_c"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Required columns missing from preprocessed data: {sorted(missing)}")

    # Race completion flag. The source dataset's non-'Finished' statuses
    # are treated as DNF/retirement categories in this project.
    df["is_dnf"] = (df["status"].fillna("").str.strip() != "Finished").astype(int)

    # Keep original finish_position unchanged; use a separate analysis field.
    df["finish_position_imputed"] = (
        df["finish_position"].fillna(20).clip(lower=1).round().astype(int)
    )

    points_map = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10,
                  6: 8, 7: 6, 8: 4, 9: 2, 10: 1}
    finish_numeric = pd.to_numeric(df["finish_position"], errors="coerce")
    df["points_scored"] = finish_numeric.map(points_map).fillna(0).astype(int)
    df["podium_finish"] = finish_numeric.between(1, 3).fillna(False).astype(int)
    df["points_finish"] = finish_numeric.between(1, 10).fillna(False).astype(int)

    # Net grid-to-finish movement. DNF entries are assigned zero movement
    # because they do not have a classified finishing position.
    df["positions_gained"] = np.where(
        df["is_dnf"].eq(0),
        pd.to_numeric(df["grid_position"], errors="coerce") - df["finish_position_imputed"],
        0
    ).astype(int)

    df["driver_age"] = df["season"] - df["driver_birth_year"]

    df["constructor_avg_pit"] = (
        df.groupby(["season", "constructor"])["avg_pit_duration_sec"]
          .transform("mean").round(3)
    )
    df["pit_efficiency_delta"] = (
        df["constructor_avg_pit"] - df["avg_pit_duration_sec"]
    ).round(3)

    # Descriptive, full-dataset aggregates for dashboard analysis.
    # Do NOT use these two columns as predictors in a prospective ML model:
    # they incorporate race outcomes from the same/full dataset.
    df["driver_circuit_avg_points"] = (
        df.groupby(["driver_name", "circuit_name"])["points_scored"]
          .transform("mean").round(2)
    )
    df["constructor_dnf_rate"] = (
        df.groupby(["season", "constructor"])["is_dnf"]
          .transform("mean").round(3)
    )

    df["track_temp_delta"] = (
        df["track_temp_c"] - df["air_temp_c"]
    ).round(1)

    df.to_csv(destination, index=False)
    print(f"Feature-engineered dataset saved: {destination}")
    print(f"Final shape: {df.shape}")
    print(f"Engineered columns: {df.shape[1] - 23}")

if __name__ == "__main__":
    main()
