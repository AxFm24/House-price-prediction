from pathlib import Path
import json
from datetime import datetime

from src.dataset import Dataset
from src.model import Model
from src.plot import plot_history

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
DATA = ROOT / "data"

runID = datetime.now().strftime("%Y%m%d%H%M%S")
print(f"Run ID: {runID}")
# Create an ID for this training session.

with open(ROOT / "config.json", "r") as file:
    config = json.load(file)

    dataset_name = config["dataset"]
    seed         = config["seed"]
    train_frac   = config["train_frac"]
    lr           = config["lr"]
    epochs       = config["epochs"]

dataset = Dataset(dataset_name, seed, train_frac)

n_features = dataset.n_features()
model = Model(n_features, lr)

for epoch in range(epochs):
    X = dataset.X
    y = dataset.target

    loss = model.step(X, y)

run_dir = RUNS / runID
run_dir.mkdir(parents=True, exist_ok=True)
# Make a space used for logging informations about this session.

model.save(run_dir / "weights.npz")
# Save this model as its weights and biases.

preprocessing = {
    "categories": dataset.categories,
    "mean": dataset.mean.to_dict(),
    "std" : dataset.std.to_dict()
}
with open(run_dir / "preprocessing.json", "w") as file:
    json.dump(preprocessing, file, indent=4)

with open(run_dir / "config.json", "w") as file:
    json.dump(config, file, indent=4)

input_template = {
    feature: None
    for feature in dataset.features
}
with open(run_dir / "input.json", "w") as file:
    json.dump(input_template, file, indent=4)

info = model.get_info()
plot_history(info, run_dir)