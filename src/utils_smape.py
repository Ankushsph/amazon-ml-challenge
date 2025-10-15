import numpy as np


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
	"""Symmetric Mean Absolute Percentage Error (0-200)."""
	y_true = np.asarray(y_true, dtype=float)
	y_pred = np.asarray(y_pred, dtype=float)
	denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
	denom = np.where(denom == 0.0, 1.0, denom)
	return float(np.mean(np.abs(y_pred - y_true) / denom) * 100.0)
