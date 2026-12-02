
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

# Load archived per-kernel experimental observations.
df = pd.read_csv(
    RESULTS / "heldout_per_graph.csv"
)

required_columns = {
    "graph",
    "method",
    "tolerance",
    "configs_needed"
}

assert required_columns.issubset(df.columns), \
    "Required result columns are missing."

# Use the same 5% target as the presentation.
df = df[
    np.isclose(df["tolerance"], 0.05)
].copy()

assert not df.empty, "No 5% tolerance results found."

assert not df.duplicated(
    ["graph", "method"]
).any(), "Duplicate graph-method results detected."

# Verify the exact held-out evaluation set.
manifest = (
    ROOT / "splits/heldout_100.txt"
).read_text().splitlines()

expected_graphs = {
    Path(name).stem
    for name in manifest
    if name.strip()
}

assert len(expected_graphs) == 100

for method, group in df.groupby("method"):
    assert set(group["graph"]) == expected_graphs, (
        f"{method} does not contain the exact "
        "100 held-out kernels."
    )

# Recalculate the main results table.
summary = (
    df.groupby("method")
    .agg(
        Kernels=("graph", "nunique"),
        Mean_Measurements=("configs_needed", "mean"),
        Median_Measurements=("configs_needed", "median"),
        Std_Dev=("configs_needed", "std"),
        Min_Measurements=("configs_needed", "min"),
        Max_Measurements=("configs_needed", "max")
    )
)

assert "Random" in summary.index

random_mean = summary.loc[
    "Random", "Mean_Measurements"
]

summary["Reduction_Percent"] = (
    1 - summary["Mean_Measurements"] / random_mean
) * 100

# Add the theoretical oracle.
summary.loc["Oracle (ideal)"] = {
    "Kernels": 100,
    "Mean_Measurements": 1.0,
    "Median_Measurements": 1.0,
    "Std_Dev": 0.0,
    "Min_Measurements": 1.0,
    "Max_Measurements": 1.0,
    "Reduction_Percent": np.nan
}

summary = summary.sort_values(
    "Mean_Measurements",
    ascending=False
)

summary["Kernels"] = summary["Kernels"].astype(int)

summary = summary.round(2)

print("\nGROUP 06 — TPU GRAPHS")
print("Main search-efficiency results")
print("Target: within 5% of best recorded runtime")
print("Evaluation: 100 held-out kernels\n")

print(summary.to_string())

summary.to_csv(
    RESULTS / "main_results.csv"
)

print("\nSaved: results/main_results.csv")
print("Oracle is a theoretical lower bound.")
print("Random values are exact expected counts.")
print("Results reproduced from archived observations.")
