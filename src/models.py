from typing import Dict, Tuple
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import make_scorer
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import FunctionTransformer


def smape_np(y_true, y_pred):
	y_true = np.asarray(y_true, dtype=float)
	y_pred = np.asarray(y_pred, dtype=float)
	den = (np.abs(y_true) + np.abs(y_pred)) / 2.0
	den = np.where(den == 0.0, 1.0, den)
	return float(np.mean(np.abs(y_pred - y_true) / den))


# lower is better, but sklearn expects higher is better, so use negative
SMAPE_SCORER = make_scorer(lambda yt, yp: -smape_np(yt, yp))


def cv_models(X: np.ndarray, y: np.ndarray, random_state: int = 42, cv_splits: int = 5) -> Tuple[str, Dict[str, float]]:
    results: Dict[str, float] = {}
    kfold = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    # Log-transform target for stability
    log_transformer = FunctionTransformer(np.log1p, inverse_func=np.expm1, check_inverse=False)

    # RandomForest (memory-friendly settings for limited RAM)
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        max_features='sqrt',
        n_jobs=1,
        random_state=random_state,
    )
    rf_ttr = TransformedTargetRegressor(regressor=rf, transformer=log_transformer)
    rf_scores = cross_val_score(rf_ttr, X, y, scoring=SMAPE_SCORER, cv=kfold, n_jobs=1, error_score=np.nan)
    rf_smape = -float(np.nanmean(rf_scores))
    if np.isfinite(rf_smape):
        results['RandomForest'] = rf_smape

    # MLP
    mlp = MLPRegressor(
        hidden_layer_sizes=(512, 256),
        activation='relu',
        solver='adam',
        learning_rate_init=1e-3,
        max_iter=200,
        random_state=random_state,
    )
    mlp_ttr = TransformedTargetRegressor(regressor=mlp, transformer=log_transformer)
    mlp_scores = cross_val_score(mlp_ttr, X, y, scoring=SMAPE_SCORER, cv=kfold, n_jobs=-1, error_score=np.nan)
    mlp_smape = -float(np.nanmean(mlp_scores))
    if np.isfinite(mlp_smape):
        results['MLP'] = mlp_smape

    # Gradient Boosting (robust, memory-friendly)
    gbr = GradientBoostingRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.9,
        random_state=random_state,
    )
    gbr_ttr = TransformedTargetRegressor(regressor=gbr, transformer=log_transformer)
    gbr_scores = cross_val_score(gbr_ttr, X, y, scoring=SMAPE_SCORER, cv=kfold, n_jobs=-1, error_score=np.nan)
    gbr_smape = -float(np.nanmean(gbr_scores))
    if np.isfinite(gbr_smape):
        results['GBR'] = gbr_smape

    # HistGradientBoosting (fast, handles large data, early stopping)
    hgb = HistGradientBoostingRegressor(
        learning_rate=0.06,
        max_depth=7,
        max_bins=255,
        l2_regularization=1e-3,
        early_stopping=True,
        validation_fraction=0.1,
        max_iter=500,
        random_state=random_state,
    )
    hgb_ttr = TransformedTargetRegressor(regressor=hgb, transformer=log_transformer)
    hgb_scores = cross_val_score(hgb_ttr, X, y, scoring=SMAPE_SCORER, cv=kfold, n_jobs=-1, error_score=np.nan)
    hgb_smape = -float(np.nanmean(hgb_scores))
    if np.isfinite(hgb_smape):
        results['HGB'] = hgb_smape

    if not results:
        # Fallback if everything failed: prefer MLP
        results['MLP'] = float('inf')
        best_name = 'MLP'
    else:
        best_name = min(results, key=results.get)
    return best_name, results


def train_best(X: np.ndarray, y: np.ndarray, best_name: str, random_state: int = 42):
    log_transformer = FunctionTransformer(np.log1p, inverse_func=np.expm1, check_inverse=False)
    if best_name == 'MLP':
        base = MLPRegressor(
            hidden_layer_sizes=(512, 256),
            activation='relu',
            solver='adam',
            learning_rate_init=1e-3,
            max_iter=400,
            random_state=random_state,
        )
        model = TransformedTargetRegressor(regressor=base, transformer=log_transformer)
    elif best_name == 'RandomForest':
        # Match memory-friendly RF settings
        base = RandomForestRegressor(
            n_estimators=300,
            max_depth=22,
            min_samples_leaf=2,
            max_features='sqrt',
            n_jobs=1,
            random_state=random_state,
        )
        model = TransformedTargetRegressor(regressor=base, transformer=log_transformer)
    elif best_name == 'GBR':
        base = GradientBoostingRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.9,
            random_state=random_state,
        )
        model = TransformedTargetRegressor(regressor=base, transformer=log_transformer)
    elif best_name == 'HGB':
        base = HistGradientBoostingRegressor(
            learning_rate=0.06,
            max_depth=7,
            max_bins=255,
            l2_regularization=1e-3,
            early_stopping=False,
            max_iter=600,
            random_state=random_state,
        )
        model = TransformedTargetRegressor(regressor=base, transformer=log_transformer)
    else:
        # Default to RF
        base = RandomForestRegressor(n_estimators=200, max_depth=20, min_samples_leaf=2, max_features='sqrt', n_jobs=1, random_state=random_state)
        model = TransformedTargetRegressor(regressor=base, transformer=log_transformer)
    model.fit(X, y)
    return model
