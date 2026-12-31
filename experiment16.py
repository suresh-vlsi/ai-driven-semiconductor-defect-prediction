import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = os.path.expanduser("~/amd_research")
DATA = os.path.join(BASE, "data/raw/secom")
RESULTS = os.path.join(BASE, "results")

os.makedirs(RESULTS, exist_ok=True)

print("=" * 70)
print("EXPERIMENT 16: SENSOR CORRELATION AND REDUNDANCY")
print("=" * 70)

X = np.loadtxt(os.path.join(DATA, "secom.data"))

# Top 20 sensors from Experiment 15
top20 = np.array([
    571, 425, 38, 12, 22, 132, 26, 14, 27, 539,
    338, 442, 91, 577, 73, 447, 181, 433, 2, 58
])

consensus80 = np.array([
    41, 65, 127, 130, 132, 288, 331,
    416, 477, 541, 570, 571, 573, 575
])

def analyze_group(name, sensors):
    print(f"\n{name}")
    print("-" * 50)

    data = pd.DataFrame(X[:, sensors])
    data = data.replace([np.inf, -np.inf], np.nan)

    corr = data.corr(method="spearman")

    pairs = []

    for i in range(len(sensors)):
        for j in range(i + 1, len(sensors)):
            value = corr.iloc[i, j]

            if abs(value) >= 0.80:
                pairs.append((
                    int(sensors[i]),
                    int(sensors[j]),
                    float(value)
                ))

    print("Sensor count:", len(sensors))
    print("Highly correlated pairs (|rho| >= 0.80):", len(pairs))

    for a, b, value in sorted(
        pairs, key=lambda item: abs(item[2]), reverse=True
    ):
        print(f"Sensor {a} <-> Sensor {b}: rho={value:.4f}")

    return corr, pairs

# Analyze top 20
corr_top20, pairs_top20 = analyze_group("TOP 20 PERMUTATION SENSORS", top20)

# Analyze consensus sensors
corr_consensus, pairs_consensus = analyze_group(
    "CONSENSUS-80 SENSORS", consensus80
)

# Save correlation matrices
corr_top20.to_csv(
    os.path.join(RESULTS, "experiment16_top20_correlation.csv")
)

corr_consensus.to_csv(
    os.path.join(RESULTS, "experiment16_consensus_correlation.csv")
)

# Heatmap for top 20
plt.figure(figsize=(13, 11))

plt.imshow(corr_top20.values, cmap="coolwarm", vmin=-1, vmax=1)

plt.colorbar(label="Spearman correlation")

plt.xticks(
    range(len(top20)),
    top20,
    rotation=90
)

plt.yticks(range(len(top20)), top20)

plt.title("Spearman Correlation — Top 20 Important SECOM Sensors")
plt.xlabel("Original sensor index")
plt.ylabel("Original sensor index")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS, "experiment16_top20_correlation.png"),
    dpi=300
)

plt.close()

print("\nSaved Experiment 16 correlation matrices and heatmap.")
print("EXPERIMENT 16 COMPLETED")
