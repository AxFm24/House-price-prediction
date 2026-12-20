from pathlib import Path
import json

from src.dataset import Dataset
from src.model import Model
from src.metrics import mse, rmse, mae, r2_score, within_rel_tolerance_log

ROOT = Path(__file__).resolve().parent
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

with open(run_dir / "config.json", "r") as file:
    config = json.load(file)

    dataset_name = config["dataset"]
    seed         = config["seed"]
    test_frac    = 1-config["train_frac"]
    lr           = config["lr"]

dataset = Dataset(dataset_name, seed, test_frac)

n_features = dataset.n_features()
model_name = next(run_dir.glob("*.npz"))
model = Model(n_features, lr, model_name = model_name)

X = dataset.X
yhat = model.predict(X)
y = dataset.target

threshold = 0.15
r2 = r2_score(y, yhat)
eval_data = {
    "run_id": runID,
    "metrics_log": {
        "mse": mse(y, yhat),
        "rmse": rmse(y, yhat),
        "mae": mae(y, yhat),
        "r2": r2,
    },
    "tolerance": {
        "rel_error_threshold": threshold,
        "within_threshold_ratio": within_rel_tolerance_log(y, yhat, threshold),
    }
}
with open(run_dir / "eval.json", "w") as file:
    json.dump(eval_data, file, indent=4)
print(json.dumps(eval_data, indent=4))