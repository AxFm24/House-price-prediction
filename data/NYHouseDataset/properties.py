import numpy as np

class Properties:
    def __init__(self):
        self.features = ["BEDS", "BATH", "PROPERTYSQFT", "TYPE", "BOROUGH", "LATITUDE", "LONGITUDE"]
        self.encode = ["TYPE", "BOROUGH"]
        self.target = ["PRICE"]

        self.TYPE_MAP = {
            "Co-op for sale": "Co-op",
            "House for sale": "House",
            "Condo for sale": "Condo",
            "Condop for sale": "Condo",
            "Multi-family home for sale": "Multi-family",
            "Townhouse for sale": "Townhouse",
        }
        
        self.BOROUGH_MAP = {
            "New York":         "Manhattan",
            "New York County":  "Manhattan",
            "Manhattan":        "Manhattan",
            "Kings County":     "Brooklyn",
            "Brooklyn":         "Brooklyn",
            "Brooklyn Heights": "Brooklyn",
            "Dumbo":            "Brooklyn",
            "Coney Island":     "Brooklyn",
            "Fort Hamilton":    "Brooklyn",
            "Queens County":    "Queens",
            "Queens":           "Queens",
            "Flushing":         "Queens",
            "Jackson Heights":  "Queens",
            "Rego Park":        "Queens",
            "Bronx County":     "Bronx",
            "The Bronx":        "Bronx",
            "East Bronx":       "Bronx",
            "Riverdale":        "Bronx",
            "Richmond County":  "Staten Island",
            "Staten Island":    "Staten Island",
        }
        self.categories = {
            "TYPE":    ["Co-op", "House", "Condo", "Multi-family", "Townhouse"],
            "BOROUGH": ["Manhattan", "Brooklyn", "Queens","Bronx","Staten Island",]
        }

        drop_cols = ["TYPE", "BOROUGH", "PRICE"]
        self.cols = [c for c in self.features if c not in drop_cols]

    def clean(self, df):
        df["TYPE"] = df["TYPE"].map(self.TYPE_MAP)
        df = df.dropna(subset=["TYPE"])
        # Keep only the 5 real housing types (Condop is merged into Condo).
        #   - Land: not a house, its BEDS/PROPERTYSQFT values are filler.
        #   - Pending, Contingent, Foreclosure, Coming Soon, For sale: sale statuses, the real house type is unknown.
        #   - Mobile house: only 1 row, too few to learn from.

        df = df[df["PRICE"] < 1e9]
        # Remove 1 row with PRICE = 2^31 - 1 (int32 overflow, a data error)

        df = df[df["LOCALITY"] != "United States"]
        df["BOROUGH"] = df["SUBLOCALITY"].map(self.BOROUGH_MAP)
        df = df.dropna(subset=(self.features+["PRICE"]))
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