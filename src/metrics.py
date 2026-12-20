import numpy as np

def mse(y, yhat):
    return float(np.mean((y - yhat)**2))

def rmse(y, yhat):
    return float(np.sqrt(mse(y, yhat)))

def mae(y, yhat):
    return float(np.mean(np.abs(y - yhat)))

def r2_score(y, yhat):
    ss_res = np.sum((y - yhat)**2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    if ss_tot == 0:
        return 0.0
    return float(1.0 - ss_res / ss_tot)

def within_rel_tolerance_log(y, yhat, threshold):
    # Expects log-scale targets/predictions so np.exp(yhat - y) maps back to relative price error.
    diff = np.clip(yhat - y, -50.0, 50.0)
    # Clamp to [-50, 50] so np.exp cannot overflow into inf on extreme errors.
    rel_err = np.abs(np.exp(diff) - 1.0)
    return float(np.mean(rel_err <= threshold))