import os
import numpy as np

path = os.path.expanduser(
    "~/amd_research/results/experiment10_repeated_nested_cv.npz"
)

data = np.load(path)

a = data["top200_pr_auc"]
b = data["consensus80_pr_auc"]
c = data["consensus100_pr_auc"]

ra = data["top200_roc_auc"]
rb = data["consensus80_roc_auc"]
rc = data["consensus100_roc_auc"]

fa = data["top200_features"]
fb = data["consensus80_features"]
fc = data["consensus100_features"]

def compare(name, baseline, candidate):
    diff = candidate - baseline

    wins = np.sum(diff > 1e-12)
    ties = np.sum(np.abs(diff) <= 1e-12)
    losses = np.sum(diff < -1e-12)

    print(f"\n{name}")
    print("-" * 55)
    print(f"Mean difference:   {np.mean(diff):+.5f}")
    print(f"Median difference: {np.median(diff):+.5f}")
    print(f"Wins: {wins}/15")
    print(f"Ties: {ties}/15")
    print(f"Losses: {losses}/15")
    print("Individual differences:")
    print(np.round(diff, 4))

print("=" * 65)
print("EXPERIMENT 11: PAIRED PERFORMANCE ANALYSIS")
print("=" * 65)

compare("PR-AUC: Consensus 80% vs Top 200", a, b)
compare("PR-AUC: Consensus 100% vs Top 200", a, c)
compare("ROC-AUC: Consensus 80% vs Top 200", ra, rb)
compare("ROC-AUC: Consensus 100% vs Top 200", ra, rc)

print("\nFEATURE REDUCTION")
print("-" * 55)

reduction80 = (1 - fb.mean() / fa.mean()) * 100
reduction100 = (1 - fc.mean() / fa.mean()) * 100

print(f"Consensus 80%: {reduction80:.2f}%")
print(f"Consensus 100%: {reduction100:.2f}%")

print("\nEXPERIMENT 11 COMPLETED")
