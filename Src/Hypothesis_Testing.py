"""
F1 Analytics - Statistical Hypothesis Testing
Run after Feature_Engineering.py.

Input:
    final/Cleaned_F1_Dataset.csv

Tests:
    1. Mann-Whitney U: grid position for podium vs non-podium entries
    2. One-way ANOVA: pit duration across constructor tiers
    3. Chi-square: weather condition vs DNF indicator
    4. Levene: variance in positions gained, Street vs High-Speed circuits

Interpret p-values using alpha = 0.05. These are observational tests;
statistical association does not establish causation.
"""
from pathlib import Path
import pandas as pd
from scipy import stats

ALPHA = 0.05

def find_project_root() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent):
        if (candidate / "final" / "Cleaned_F1_Dataset.csv").exists():
            return candidate
    raise FileNotFoundError("Could not find final/Cleaned_F1_Dataset.csv.")

def report(name: str, statistic: float, p_value: float) -> None:
    decision = "Reject H0 (statistically significant)" if p_value < ALPHA else "Fail to reject H0"
    print(f"{name}: statistic={statistic:.4f}, p-value={p_value:.6g}")
    print(f"Decision at alpha={ALPHA}: {decision}\n")

def main() -> None:
    root = find_project_root()
    df = pd.read_csv(root / "final" / "Cleaned_F1_Dataset.csv")
    print(f"Loaded cleaned dataset: {df.shape}\n")

    # H1: Podium finishers tend to start from a better (smaller-numbered) grid.
    podium = df.loc[df["podium_finish"] == 1, "grid_position"].dropna()
    non_podium = df.loc[df["podium_finish"] == 0, "grid_position"].dropna()
    if len(podium) and len(non_podium):
        stat, p = stats.mannwhitneyu(podium, non_podium, alternative="less")
        print(f"Mean grid — podium: {podium.mean():.2f}; non-podium: {non_podium.mean():.2f}")
        report("H1 Mann-Whitney U", stat, p)
    else:
        print("H1 skipped: one comparison group is empty.\n")

    # H2: Pit-duration means differ across constructor tiers.
    tiers = ["Top", "Midfield", "Backmarker"]
    groups = [
        df.loc[df["constructor_tier"] == tier, "avg_pit_duration_sec"].dropna()
        for tier in tiers
    ]
    groups = [group for group in groups if len(group)]
    if len(groups) >= 2:
        stat, p = stats.f_oneway(*groups)
        print("Pit duration means by tier:")
        for tier in tiers:
            vals = df.loc[df["constructor_tier"] == tier, "avg_pit_duration_sec"].dropna()
            if len(vals):
                print(f"  {tier}: {vals.mean():.3f} seconds")
        report("H2 One-way ANOVA", stat, p)
    else:
        print("H2 skipped: fewer than two non-empty tiers.\n")

    # H3: Association between weather category and DNF status.
    contingency = pd.crosstab(df["weather"], df["is_dnf"])
    if contingency.shape[0] >= 2 and contingency.shape[1] >= 2:
        chi2, p, dof, expected = stats.chi2_contingency(contingency)
        print("Weather vs DNF contingency table:")
        print(contingency)
        report("H3 Chi-square test", chi2, p)
    else:
        print("H3 skipped: contingency table needs at least two rows and columns.\n")

    # H4: Compare variance in net positions gained for Street vs High-Speed.
    finished = df[df["is_dnf"] == 0]
    street = finished.loc[finished["circuit_type"] == "Street", "positions_gained"].dropna()
    high_speed = finished.loc[finished["circuit_type"] == "High-Speed", "positions_gained"].dropna()
    if len(street) >= 2 and len(high_speed) >= 2:
        stat, p = stats.levene(street, high_speed)
        print(f"Std dev — Street: {street.std():.3f}; High-Speed: {high_speed.std():.3f}")
        report("H4 Levene variance test", stat, p)
    else:
        print("H4 skipped: insufficient Street or High-Speed observations.")

    print("Reminder: observations are repeated within races and drivers; "
          "these simple tests are exploratory and should be interpreted accordingly.")

if __name__ == "__main__":
    main()
