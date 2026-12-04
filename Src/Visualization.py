"""
F1 Analytics - Exploratory Data Visualization
Run after Feature_Engineering.py.

Input:
    final/Cleaned_F1_Dataset.csv

Output:
    Dashboard/eda_summary_plots.png
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def find_project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent):
        if (candidate / "final" / "Cleaned_F1_Dataset.csv").exists():
            return candidate
    raise FileNotFoundError("Could not find final/Cleaned_F1_Dataset.csv.")

def main() -> None:
    root = find_project_root()
    df = pd.read_csv(root / "final" / "Cleaned_F1_Dataset.csv")
    output_dir = root / "Dashboard"
    output_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="darkgrid", palette="viridis")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    numeric_columns = [
        "grid_position", "finish_position_imputed", "points_scored",
        "avg_pit_duration_sec", "quali_gap_to_pole_sec",
        "positions_gained", "constructor_dnf_rate",
        "fastest_lap_speed_kmh"
    ]
    corr = df[numeric_columns].corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=axes[0, 0])
    axes[0, 0].set_title("Feature Correlation Matrix")

    sns.boxplot(
        data=df, x="constructor_tier", y="avg_pit_duration_sec",
        order=["Top", "Midfield", "Backmarker"], ax=axes[0, 1]
    )
    axes[0, 1].set_title("Pit Stop Duration by Constructor Tier")
    axes[0, 1].set_xlabel("Constructor Tier")
    axes[0, 1].set_ylabel("Average Pit Duration (seconds)")

    dnf_weather = (
        df.groupby("weather", as_index=False)["is_dnf"].mean()
          .sort_values("is_dnf", ascending=False)
    )
    sns.barplot(data=dnf_weather, x="weather", y="is_dnf", color="#4C72B0", ax=axes[1, 0])
    axes[1, 0].set_title("DNF Rate Across Weather Conditions")
    axes[1, 0].set_xlabel("Weather")
    axes[1, 0].set_ylabel("DNF Rate")
    axes[1, 0].tick_params(axis="x", rotation=25)

    finished = df[df["is_dnf"] == 0].dropna(
        subset=["grid_position", "finish_position"]
    )
    sample = finished.sample(min(2000, len(finished)), random_state=42)
    sns.regplot(
        data=sample, x="grid_position", y="finish_position",
        scatter_kws={"alpha": 0.2}, line_kws={"color": "red"},
        ax=axes[1, 1]
    )
    axes[1, 1].set_title("Starting Grid vs Finishing Position")
    axes[1, 1].set_xlabel("Grid Position")
    axes[1, 1].set_ylabel("Actual Finishing Position")

    fig.tight_layout()
    output_path = output_dir / "eda_summary_plots.png"
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.show()
    print(f"Saved visualization: {output_path}")

if __name__ == "__main__":
    main()
