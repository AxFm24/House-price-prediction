import numpy as np

class Model:
    def __init__(self, n_features, lr, model_name=None):
        if model_name is not None:
            with np.load(model_name) as data:
                self.w = data["w"]
                self.b = data["b"]
        else:
            self.w = np.zeros((n_features, 1), dtype=np.float64)  # w.shape = (n, 1)
            self.b = np.zeros((1, 1), dtype=np.float64)           # b.shape = (1, 1)
        
        self.lr = lr
        self.history = {"train": []}

    def predict(self, X):
        return X @ self.w + self.b

    def loss(self, yhat, y):
        return np.mean((yhat-y)**2)

    def step(self, X, y):
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        yhat = self.predict(X).reshape(-1, 1)
        loss = self.loss(yhat, y)
        self.history["train"].append(loss)

        m = X.shape[0]
        grad_yhat = (2/m)*(yhat - y)
        dw = X.T @ grad_yhat
        db = np.sum(grad_yhat, axis=0, keepdims=True)

        self.w -= self.lr * dw
        self.b -= self.lr * db

        return loss

    def save(self, path):
        np.savez(path, w=self.w, b=self.b)

    def get_info(self):
        return {
            "epochs": len(self.history["train"]),
            "history": self.history,
        }