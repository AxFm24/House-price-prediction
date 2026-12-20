import numpy as np

class Properties:
    def __init__(self):
        self.features = [
            "BEDS", "BATH", "SQFT_LIVING", "SQFT_LOT", "FLOORS", "WATERFRONT",
            "VIEW", "CONDITION", "GRADE", "SQFT_ABOVE", "SQFT_BASEMENT",
            "YR_BUILT", "YR_RENOVATED", "LATITUDE", "LONGITUDE"
        ]
        self.encode = []
        self.target = ["PRICE"]

        self.RENAME_MAP = {
            "price":         "PRICE",
            "bedrooms":      "BEDS",
            "bathrooms":     "BATH",
            "sqft_living":   "SQFT_LIVING",
            "sqft_lot":      "SQFT_LOT",
            "floors":        "FLOORS",
            "waterfront":    "WATERFRONT",
            "view":          "VIEW",
            "condition":     "CONDITION",
            "grade":         "GRADE",
            "sqft_above":    "SQFT_ABOVE",
            "sqft_basement": "SQFT_BASEMENT",
            "yr_built":      "YR_BUILT",
            "yr_renovated":  "YR_RENOVATED",
            "lat":           "LATITUDE",
            "long":          "LONGITUDE",
        }
        self.categories = {}
        # No categorical columns in this dataset: every feature is numeric.

        drop_cols = self.encode + self.target
        self.cols = [c for c in self.features if c not in drop_cols]

    def clean(self, df):
        df = df.rename(columns=self.RENAME_MAP)

        df = df[df["BEDS"] < 30]
        # Remove 1 row with BEDS = 33 (data error, SQFT_LIVING is only 1620).

        df = df.dropna(subset=(self.features+self.target))
        return df

    def get_mean(self, df):
        df = df.copy()
        df[self.cols] = df[self.cols].astype(np.float64)
        mean = df[self.cols].mean(axis=0)
        return mean

    def get_std(self, df):
        df = df.copy()
        df[self.cols] = df[self.cols].astype(np.float64)
        std = df[self.cols].std(axis=0)
        std = std.replace(0, 1.0)
        return std

    def normalize(self, df):
        df = df.copy()
        df[self.cols] = df[self.cols].astype(np.float64)
        mean = df[self.cols].mean(axis=0)
        std = df[self.cols].std(axis=0)
        std = std.replace(0, 1.0)
        df[self.cols] = (df[self.cols] - mean) / std
        return df