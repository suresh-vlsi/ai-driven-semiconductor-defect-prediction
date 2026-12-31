import os
import numpy as np
import pandas as pd

BASE = os.path.expanduser("~/amd_research")
RESULTS = os.path.join(BASE, "results")

path = os.path.join(
    RESULTS,
    "experiment18_repeated_sensor_reduction.csv"
)

df = pd.read_csv(path)

metrics = ["PR_AUC", "ROC_AUC", "precision", "recall", "F1"]

reference = df[
    df["configuration"] == "Consensus80"
].set_index("fold")

candidates = {
    "Without_573": df[
        df["configuration"] == "Without_573"
    ].set_index("fold"),

    "Without_575": df[
        df["configuration"] == "Without_575"
    ].set_index("fold")
}

print("=" * 70)
print("EXPERIMENT 19: PAIRED SENSOR REDUCTION ANALYSIS")
print("=" * 70)

summary = []

for name, candidate in candidates.items():

    print("\nComparison: Consensus80 vs", name)
    print("-" * 60)

    for metric in metrics:

        differences = (
            candidate.loc[reference.index, metric]
            - reference[metric]
        ).to_numpy()

        wins = int(np.sum(differences > 1e-12))
        losses = int(np.sum(differences < -1e-12))
        ties = len(differences) - wins - losses

        mean_diff = differences.mean()
        median_diff = np.median(differences)
        sd_diff = differences.std(ddof=1)

        # Descriptive normal interval only; folds are dependent.
        margin = 1.96 * sd_diff / np.sqrt(len(differences))

        print(f"\nMetric: {metric}")
        print(f"Mean difference   : {mean_diff:+.6f}")
        print(f"Median difference : {median_diff:+.6f}")
        print(f"Wins / losses / ties: {wins} / {losses} / {ties}")
        print(
            f"Descriptive 95% interval: "
            f"[{mean_diff-margin:+.6f}, "
            f"{mean_diff+margin:+.6f}]"
        )

        summary.append({
            "comparison": name,
            "metric": metric,
            "mean_difference": mean_diff,
            "median_difference": median_diff,
            "wins": wins,
            "losses": losses,
            "ties": ties
        })

out = pd.DataFrame(summary)

save_path = os.path.join(
    RESULTS,
    "experiment19_paired_comparison.csv"
)

out.to_csv(save_path, index=False)

print("\nSaved:", save_path)

print(
    "\nCAUTION: Repeated CV folds overlap. "
    "The displayed intervals are descriptive and must not be "
    "interpreted as formal independent-sample confidence intervals."
)

print("\nEXPERIMENT 19 COMPLETED")
