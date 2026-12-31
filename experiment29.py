import os
import json
import hashlib
import py_compile
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

BASE = Path(__file__).resolve().parent
DATA = BASE / "data/raw/secom"
MODELS = BASE / "models"
RESULTS = BASE / "results"

checks = []

def record(name, passed, detail=""):
    checks.append({
        "check": name,
        "status": "PASS" if passed else "FAIL",
        "detail": str(detail)
    })
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")

print("=" * 65)
print("EXPERIMENT 29: REPOSITORY INTEGRITY AUDIT")
print("=" * 65)

# 1. Documentation
for filename in ["README.md", "MODEL_CARD.md", "requirements.txt", ".gitignore"]:
    path = BASE / filename
    record(f"Documentation: {filename}", path.exists() and path.stat().st_size > 0)

# 2. Dataset
data_file = DATA / "secom.data"
label_file = DATA / "secom_labels.data"

if data_file.exists() and label_file.exists():
    X = np.loadtxt(data_file)
    labels = np.loadtxt(label_file, usecols=[0])
    y = (labels == 1).astype(int)

    record("Dataset dimensions", X.shape == (1567, 590), X.shape)
    record("Label dimensions", y.shape == (1567,), y.shape)
    record("Class distribution",
           int(y.sum()) == 104 and int((y == 0).sum()) == 1463,
           f"PASS={int((y == 0).sum())}, FAIL={int(y.sum())}")
    record("Missing sensor values", int(np.isnan(X).sum()) == 41951,
           int(np.isnan(X).sum()))
else:
    record("Dataset files", False, "SECOM data or labels missing")

# 3. Python syntax
scripts = sorted(BASE.glob("*.py"))
compile_failures = []

for script in scripts:
    try:
        py_compile.compile(str(script), doraise=True)
    except Exception as exc:
        compile_failures.append(f"{script.name}: {exc}")

record("Python syntax compilation", not compile_failures,
       f"{len(scripts)} scripts checked; {len(compile_failures)} failures")

for failure in compile_failures:
    print("  ", failure)

# 4. Final model artifacts and hashes
manifest_path = RESULTS / "experiment24_model_manifest.json"

if manifest_path.exists():
    manifest = json.loads(manifest_path.read_text())

    for name in ["Top200", "Consensus80"]:
        entry = manifest["models"][name]
        model_path = MODELS / entry["file"]

        exists = model_path.exists()
        hash_ok = False
        load_ok = False

        if exists:
            digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
            hash_ok = digest == entry["sha256"]

            try:
                artifact = joblib.load(model_path)
                load_ok = (
                    artifact["feature_count"] == entry["features"]
                    and artifact["name"] == name
                )
            except Exception:
                load_ok = False

        record(f"{name} artifact exists", exists, model_path.name)
        record(f"{name} SHA-256", hash_ok)
        record(f"{name} load and metadata", load_ok)
else:
    record("Experiment 24 manifest", False, "Manifest missing")

# 5. Experiment outputs
expected_results = [
    "experiment21_model_selection_metrics.csv",
    "experiment21_model_freeze.json",
    "experiment22_strict_nested_cv.csv",
    "experiment22_strict_nested_cv_summary.csv",
    "experiment23_paired_comparison.csv",
    "experiment24_model_manifest.json",
    "experiment25_inference_smoke_test.csv",
    "experiment26_demo_predictions.csv",
]

for filename in expected_results:
    path = RESULTS / filename
    record(f"Result: {filename}", path.exists() and path.stat().st_size > 0)

# 6. Prediction interface
predictor = BASE / "predict_secom.py"
record("Prediction interface exists", predictor.exists())

# 7. Git configuration
gitignore = BASE / ".gitignore"
if gitignore.exists():
    content = gitignore.read_text()
    record("Virtual environment ignored", ".venv/" in content)
    record("Environment secrets ignored", ".env" in content)
    record("Python cache ignored", "__pycache__/" in content)

# 8. Git repository status
try:
    result = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=BASE, capture_output=True, text=True
    )
    is_repo = result.returncode == 0
except FileNotFoundError:
    is_repo = False

record("Git repository initialized", is_repo)

# 9. Save audit report
report = {
    "experiment": 29,
    "title": "Repository Integrity Audit",
    "checks_total": len(checks),
    "checks_passed": sum(x["status"] == "PASS" for x in checks),
    "checks_failed": sum(x["status"] == "FAIL" for x in checks),
    "checks": checks
}

output = RESULTS / "experiment29_repository_audit.json"
output.write_text(json.dumps(report, indent=2))

print("\n" + "=" * 65)
print("AUDIT SUMMARY")
print("=" * 65)
print("Total checks:", report["checks_total"])
print("Passed:", report["checks_passed"])
print("Failed:", report["checks_failed"])
print("Report:", output)

if report["checks_failed"] == 0:
    print("\nREPOSITORY AUDIT: ALL CHECKS PASSED")
else:
    print("\nREPOSITORY AUDIT: REVIEW REQUIRED")
