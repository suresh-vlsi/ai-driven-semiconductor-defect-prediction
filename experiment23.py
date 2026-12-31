import os
import numpy as np
import pandas as pd

BASE = os.path.expanduser("~/research_restore/amd_research")
RESULTS = os.path.join(BASE, "results")

df = pd.read_csv(
    os.path.join(RESULTS, "experiment22_strict_nested_cv.csv")
)

metrics = [
    "PR_AUC", "ROC_AUC", "precision",
    "recall", "F1", "specificity", "FPR"
]

wide = {
    name: df[df.configuration == name].set_index("run")
    for name in ["Top200", "Consensus80"]
}

records = []

print("=" * 72)
print("EXPERIMENT 23: PAIRED MODEL COMPARISON")
print("=" * 72)

for metric in metrics:
    a = wide["Top200"][metric].sort_index()
    b = wide["Consensus80"][metric].sort_index()

    # Positive difference favours Consensus80.
    diff = b - a

    wins = int((diff > 1e-12).sum())
    losses = int((diff < -1e-12).sum())
    ties = len(diff) - wins - losses

    print(f"\n{metric}")
    print(f"Top200 mean       : {a.mean():.6f}")
    print(f"Consensus80 mean  : {b.mean():.6f}")
    print(f"Mean difference   : {diff.mean():+.6f}")
    print(f"Median difference : {diff.median():+.6f}")
    print(f"Consensus wins / losses / ties: {wins}/{losses}/{ties}")

    records.append({
        "metric": metric,
        "top200_mean": a.mean(),
        "consensus80_mean": b.mean(),
        "mean_difference_consensus_minus_top200": diff.mean(),
        "median_difference": diff.median(),
        "consensus_wins": wins,
        "top200_wins": losses,
        "ties": ties
    })

out = pd.DataFrame(records)
path = os.path.join(RESULTS, "experiment23_paired_comparison.csv")
out.to_csv(path, index=False)

print("\nSaved:", path)

print(
    "\nNOTE: Repeated outer folds overlap. "
    "These paired summaries are descriptive, not formal independent-sample inference."
)
print("\nEXPERIMENT 23 COMPLETED")
