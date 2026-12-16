"""The null predictor repeats the native CDM image."""
import numpy as np



def predict_identity(x):
    return np.repeat(np.asarray(x, dtype=float)[:, None], 3, axis=1)
