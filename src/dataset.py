import pandas as pd
import numpy as np
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

class Dataset:
    def __init__(self, dataset_name, seed, frac):
        data_pth = ROOT / "data" / dataset_name / f"{dataset_name}.csv"
        df = pd.read_csv(data_pth).drop_duplicates()

        module_path = f"data.{dataset_name}.properties"
        preprocess_mod = import_module(module_path)
        # Import properties of the dataset.

        properties = preprocess_mod.Properties()
        self.features = properties.features
        df = properties.clean(df)

        if frac>0.5:
            df = df.sample(frac=frac, random_state=seed).reset_index(drop=True)
        else:
            tempdf = df.sample(frac=1-frac, random_state=seed)
            df = df.drop(tempdf.index).reset_index(drop=True)
        # The bigger part is used to train the model, and the remainder is for evaluation.

        self.mean = properties.get_mean(df)
        self.std = properties.get_std(df)
        # log mean and std.

        self.categories = properties.categories
        # Log categories.

        for col, cats in properties.categories.items():
            df[col] = pd.Categorical(df[col], categories=sorted(cats))
        df = properties.normalize(df)
        X = pd.get_dummies(
            df[self.features], 
            columns=properties.encode, 
            dtype=int, 
            drop_first=True
        )
        # Pick the needed columns (features) and one-hot encode TYPE and BOROUGH in the dataframe.

        target = df[properties.target]

        self.X = X.to_numpy(dtype=np.float64)
        self.target = target.to_numpy(dtype=np.float64)
        self.target = np.log1p(self.target)

    def n_features(self):
        return self.X.shape[1]