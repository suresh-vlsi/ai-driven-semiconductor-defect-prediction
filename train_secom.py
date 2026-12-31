import os
import random
import time
import numpy as np
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    confusion_matrix
)

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

# Load data
ROOT = os.path.expanduser("~/amd_research")
DATA = ROOT + "/data/raw/secom"

X = np.loadtxt(DATA + "/secom.data")
labels = np.loadtxt(DATA + "/secom_labels.data", usecols=0)

# 1 = FAIL, -1 = PASS
y = (labels == 1).astype(np.float32)

# Stratified 70/15/15 split
indices = np.arange(len(y))

train_idx, temp_idx = train_test_split(
    indices, test_size=0.30,
    random_state=SEED, stratify=y
)

val_idx, test_idx = train_test_split(
    temp_idx, test_size=0.50,
    random_state=SEED, stratify=y[temp_idx]
)

X_train_raw = X[train_idx].copy()
X_val_raw = X[val_idx].copy()
X_test_raw = X[test_idx].copy()

y_train = y[train_idx]
y_val = y[val_idx]
y_test = y[test_idx]

# 2. Median imputation fitted ONLY on training data
medians = np.zeros(X_train_raw.shape[1])

for j in range(X_train_raw.shape[1]):
    valid = X_train_raw[:, j][np.isfinite(X_train_raw[:, j])]
    medians[j] = np.median(valid) if len(valid) else 0.0

def impute(data):
    data = data.copy()
    bad = ~np.isfinite(data)
    data[bad] = np.take(medians, np.where(bad)[1])
    return data

X_train = impute(X_train_raw)
X_val = impute(X_val_raw)
X_test = impute(X_test_raw)

# 3. Remove constant features based on training data
keep = np.std(X_train, axis=0) > 1e-12

X_train = X_train[:, keep]
X_val = X_val[:, keep]
X_test = X_test[:, keep]

# 4. Standardization fitted ONLY on training data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

print("\nDATA SPLIT")
print("Training:", X_train.shape, "Failures:", int(y_train.sum()))
print("Validation:", X_val.shape, "Failures:", int(y_val.sum()))
print("Testing:", X_test.shape, "Failures:", int(y_test.sum()))
print("Features retained:", int(keep.sum()))

# Convert to GPU tensors
def tensor(data):
    return torch.tensor(data, dtype=torch.float32, device=DEVICE)

XT = tensor(X_train)
XV = tensor(X_val)
XTEST = tensor(X_test)

YT = tensor(y_train).reshape(-1, 1)
YV = tensor(y_val).reshape(-1, 1)

# 5. MLP model
class DefectMLP(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)

model = DefectMLP(X_train.shape[1]).to(DEVICE)

# Weighted loss for rare FAIL samples
positive = float(y_train.sum())
negative = float(len(y_train) - positive)

pos_weight = torch.tensor(
    [negative / positive],
    dtype=torch.float32,
    device=DEVICE
)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = torch.optim.AdamW(
    model.parameters(), lr=0.001, weight_decay=1e-4
)

# 6. Training with validation-based early stopping
best_ap = -1
best_state = None
patience = 15
wait = 0
epochs = 100
batch_size = 64

start = time.perf_counter()

for epoch in range(epochs):
    model.train()
    order = torch.randperm(len(XT), device=DEVICE)
    total_loss = 0

    for start_idx in range(0, len(XT), batch_size):
        idx = order[start_idx:start_idx + batch_size]

        optimizer.zero_grad()
        logits = model(XT[idx])
        loss = criterion(logits, YT[idx])
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(idx)

    model.eval()
    with torch.no_grad():
        val_prob = torch.sigmoid(model(XV)).cpu().numpy().ravel()

    ap = average_precision_score(y_val, val_prob)

    if ap > best_ap:
        best_ap = ap
        best_state = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        }
        wait = 0
    else:
        wait += 1

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch+1:03d} | "
            f"Loss {total_loss/len(XT):.4f} | "
            f"Validation PR-AUC {ap:.4f}"
        )

    if wait >= patience:
        print("Early stopping at epoch", epoch + 1)
        break

training_time = time.perf_counter() - start

model.load_state_dict(best_state)
model.eval()

# 7. Select threshold using validation data only
with torch.no_grad():
    val_prob = torch.sigmoid(model(XV)).cpu().numpy().ravel()

thresholds = np.linspace(0.05, 0.95, 91)
best_threshold = 0.5
best_f1 = -1

for threshold in thresholds:
    pred = (val_prob >= threshold).astype(int)
    score = f1_score(y_val, pred, zero_division=0)

    if score > best_f1:
        best_f1 = score
        best_threshold = threshold

# 8. Final untouched test evaluation
with torch.no_grad():
    test_prob = torch.sigmoid(model(XTEST)).cpu().numpy().ravel()

test_pred = (test_prob >= best_threshold).astype(int)

print("\nFINAL TEST RESULTS")
print("==================")
print(f"Threshold: {best_threshold:.2f}")
print(f"Accuracy:  {accuracy_score(y_test, test_pred):.4f}")
print(f"Precision: {precision_score(y_test, test_pred, zero_division=0):.4f}")
print(f"Recall:    {recall_score(y_test, test_pred, zero_division=0):.4f}")
print(f"F1 Score:  {f1_score(y_test, test_pred, zero_division=0):.4f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, test_prob):.4f}")
print(f"PR-AUC:    {average_precision_score(y_test, test_prob):.4f}")
print("Confusion Matrix:")
print(confusion_matrix(y_test, test_pred))
print(f"\nTraining time: {training_time:.2f} seconds")

# 9. Save model and preprocessing
os.makedirs(ROOT + "/models", exist_ok=True)
os.makedirs(ROOT + "/results", exist_ok=True)

torch.save({
    "model_state": best_state,
    "input_features": int(keep.sum()),
    "threshold": float(best_threshold)
}, ROOT + "/models/secom_mlp.pt")

np.savez(
    ROOT + "/models/secom_preprocessing.npz",
    medians=medians,
    keep=keep,
    scaler_mean=scaler.mean_,
    scaler_scale=scaler.scale_
)

print("\nModel and preprocessing saved successfully.")
print("GPU:", torch.cuda.get_device_name(0))
