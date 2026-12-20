from pathlib import Path
from importlib import import_module
import json
import numpy as np
import pandas as pd

from src.dataset import Dataset
from src.model import Model
from src.metrics import mse, rmse, mae, r2_score, within_rel_tolerance_log

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RUNS = ROOT / "runs"

order = 0
runs = []
for item in sorted(RUNS.iterdir()):
    if item.is_dir():
        print(f"[{order+1}] {item.name}")
        runs.append(item.name)
        order += 1

runID = runs[int(input("Type a corresponding number of your selected session: "))-1]
run_dir = ROOT / "runs" / runID

model_name = next(run_dir.glob("*.npz"))
model = Model(1, 0, model_name = model_name)

with open(run_dir / "config.json", "r") as file:
    config = json.load(file)
    dataset_name = config.get("dataset_name") or config["dataset"]

with open(run_dir / "preprocessing.json", "r") as file:
    preprocessing = json.load(file)

    categories = preprocessing["categories"]
    mean = pd.DataFrame([preprocessing["mean"]])
    std = pd.DataFrame([preprocessing["std"]])

with open(run_dir / "input.json", "r") as file:
    data = json.load(file)
    df = pd.DataFrame([data])

df[mean.columns] = (df[mean.columns] - mean) / std
# Standardize before encoding.

encode_cols = []
for key, cats in categories.items():
    col = key
    encode_cols.append(col)

    df[col] = pd.Categorical(
        df[col],
        categories=sorted(cats)
    )

df = pd.get_dummies(
    df,
    columns=encode_cols,
    drop_first=True,
    dtype=int
)

X = df.to_numpy(dtype=np.float64)
prediction = model.predict(X)
print(f"Model prediction: {np.expm1(prediction).item()}")