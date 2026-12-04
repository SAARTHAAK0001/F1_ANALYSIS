"""
F1 Analytics - Data Preprocessing
Run from the project root or from this Python_Scripts folder.

Input:
    final/F1_Raw_Dataset.csv

Output:
    final/F1_Preprocessed_Dataset.csv

This script removes exact duplicate rows, imputes selected sensor/operational
measurements using group medians (with a global-median fallback), and trims
whitespace from text columns. Missing finish_position values are deliberately
preserved because they represent entries without a classified finishing
position (for example, retirements).
"""
from pathlib import Path
import pandas as pd

def find_project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent):
        if (candidate / "final" / "F1_Raw_Dataset.csv").exists():
            return candidate
    raise FileNotFoundError(
        "Could not find final/F1_Raw_Dataset.csv. Place this script in the "
        "project root or in a Python_Scripts subfolder."
    )

def grouped_median_impute(df: pd.DataFrame, column: str, group_column: str) -> None:
    """Fill nulls with the median of their group, then the overall median."""
    if column not in df.columns:
        print(f"Skipping {column}: column not found.")
        return
    overall_median = df[column].median()
    group_medians = df.groupby(group_column, dropna=False)[column].transform("median")
    df[column] = df[column].fillna(group_medians)
    if pd.notna(overall_median):
        df[column] = df[column].fillna(overall_median)

def main() -> None:
    root = find_project_root()
    source = root / "final" / "F1_Raw_Dataset.csv"
    destination = root / "final" / "F1_Preprocessed_Dataset.csv"

    df_raw = pd.read_csv(source)
    print(f"Raw dataset shape: {df_raw.shape}")
    print(f"Exact duplicate rows: {df_raw.duplicated().sum()}")
    print("Missing values before processing:")
    print(df_raw.isna().sum()[df_raw.isna().sum() > 0])

    df = df_raw.drop_duplicates().copy()

    required = {"circuit_name", "constructor"}
    missing_required = required - set(df.columns)
    if missing_required:
        raise ValueError(f"Required grouping columns missing: {sorted(missing_required)}")

    grouped_median_impute(df, "air_temp_c", "circuit_name")
    grouped_median_impute(df, "fastest_lap_speed_kmh", "circuit_name")
    grouped_median_impute(df, "avg_pit_duration_sec", "constructor")

    # Trim whitespace without changing proper brand/name capitalization.
    for column in df.select_dtypes(include=["object"]).columns:
        df[column] = df[column].str.strip()

    print(f"Processed dataset shape: {df.shape}")
    print("Remaining missing values:")
    print(df.isna().sum()[df.isna().sum() > 0])

    # Do not fill finish_position: missing values are meaningful for DNFs.
    df.to_csv(destination, index=False)
    print(f"Saved: {destination}")

if __name__ == "__main__":
    main()
