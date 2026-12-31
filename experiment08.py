import os
import numpy as np

path = os.path.expanduser(
    "~/amd_research/results/experiment07_feature_stability.npz"
)

data = np.load(path)

configs = [50, 100, 200]
frequency_maps = {}

print("=" * 65)
print("EXPERIMENT 08: CONSENSUS SENSOR IDENTIFICATION")
print("=" * 65)

for k in configs:
    freq = data[f"selection_frequency_{k}"]
    frequency_maps[k] = freq

    stable_80 = np.where(freq >= 12)[0]
    stable_100 = np.where(freq == 15)[0]

    print(f"\nTop {k} configuration")
    print(f"At least 80% stable: {len(stable_80)} sensors")
    print(f"100% stable: {len(stable_100)} sensors")
    print("100% stable sensor indices:", stable_100.tolist())

consensus_80 = set(np.where(
    frequency_maps[50] >= 12
)[0])

consensus_80 &= set(np.where(
    frequency_maps[100] >= 12
)[0])

consensus_80 &= set(np.where(
    frequency_maps[200] >= 12
)[0])

consensus_100 = set(np.where(
    frequency_maps[50] == 15
)[0])

consensus_100 &= set(np.where(
    frequency_maps[100] == 15
)[0])

consensus_100 &= set(np.where(
    frequency_maps[200] == 15
)[0])

print("\n" + "=" * 65)
print("CONSENSUS RESULTS")
print("=" * 65)

print("Sensors stable at >=80% in all configurations:")
print(sorted(consensus_80))

print("\nSensors stable at 100% in all configurations:")
print(sorted(consensus_100))

np.savez_compressed(
    os.path.expanduser(
        "~/amd_research/results/experiment08_consensus_sensors.npz"
    ),
    consensus_80=np.array(sorted(consensus_80)),
    consensus_100=np.array(sorted(consensus_100))
)

print("\nExperiment 08 results saved.")
