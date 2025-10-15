from typing import Dict, Tuple
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.svm import SVR
from sklearn.model_selection import KFold, cross_val_score, GridSearchCV
from sklearn.metrics import make_scorer
from sklearn.preprocessing import StandardScaler, RobustScaler
import joblib


def smape_np(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    den = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    den = np.where(den == 0.0, 1.0, den)
    return float(np.mean(np.abs(y_pred - y_true) / den))


# lower is better, but sklearn expects higher is better, so use negative
SMAPE_SCORER = make_scorer(lambda yt, yp: -smape_np(yt, yp))


def cv_models_optimized(X: np.ndarray, y: np.ndarray, random_state: int = 42, cv_splits: int = 5) -> Tuple[str, Dict[str, float]]:
    """Optimized cross-validation with better models and hyperparameters"""
    results: Dict[str, float] = {}
    kfold = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    
    print("Cross-validating optimized models...")
    
    # 1. HistGradientBoostingRegressor (usually best for tabular data)
    hgb = HistGradientBoostingRegressor(
        max_iter=1000,
        learning_rate=0.1,
        max_depth=10,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=random_state,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
    )
    hgb_scores = cross_val_score(hgb, X, y, scoring=SMAPE_SCORER, cv=kfold, n_jobs=1, error_score=np.nan)
    hgb_smape = -float(np.nanmean(hgb_scores))
    if np.isfinite(hgb_smape):
        results['HGB'] = hgb_smape
        print(f"HGB SMAPE: {hgb_smape:.4f}")
    
    # 2. GradientBoostingRegressor with optimized params
    gbr = GradientBoostingRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=8,
        min_samples_leaf=10,
        subsample=0.8,
        random_state=random_state,
    )
    gbr_scores = cross_val_score(gbr, X, y, scoring=SMAPE_SCORER, cv=kfold, n_jobs=1, error_score=np.nan)
    gbr_smape = -float(np.nanmean(gbr_scores))
    if np.isfinite(gbr_smape):
        results['GBR'] = gbr_smape
        print(f"GBR SMAPE: {gbr_smape:.4f}")
    
    # 3. RandomForest with optimized params
    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=15,
        min_samples_leaf=5,
        min_samples_split=10,
        max_features='sqrt',
        bootstrap=True,
        n_jobs=1,
        random_state=random_state,
    )
    rf_scores = cross_val_score(rf, X, y, scoring=SMAPE_SCORER, cv=kfold, n_jobs=1, error_score=np.nan)
    rf_smape = -float(np.nanmean(rf_scores))
    if np.isfinite(rf_smape):
        results['RandomForest'] = rf_smape
        print(f"RandomForest SMAPE: {rf_smape:.4f}")
    
    # 4. ExtraTreesRegressor
    et = ExtraTreesRegressor(
        n_estimators=300,
        max_depth=15,
        min_samples_leaf=5,
        min_samples_split=10,
        max_features='sqrt',
        bootstrap=True,
        n_jobs=1,
        random_state=random_state,
    )
    et_scores = cross_val_score(et, X, y, scoring=SMAPE_SCORER, cv=kfold, n_jobs=1, error_score=np.nan)
    et_smape = -float(np.nanmean(et_scores))
    if np.isfinite(et_smape):
        results['ExtraTrees'] = et_smape
        print(f"ExtraTrees SMAPE: {et_smape:.4f}")
    
    # 5. MLP with optimized architecture
    mlp = MLPRegressor(
        hidden_layer_sizes=(512, 256, 128),
        activation='relu',
        solver='adam',
        learning_rate_init=0.001,
        learning_rate='adaptive',
        max_iter=1000,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=random_state,
    )
    mlp_scores = cross_val_score(mlp, X, y, scoring=SMAPE_SCORER, cv=kfold, n_jobs=1, error_score=np.nan)
    mlp_smape = -float(np.nanmean(mlp_scores))
    if np.isfinite(mlp_smape):
        results['MLP'] = mlp_smape
        print(f"MLP SMAPE: {mlp_smape:.4f}")
    
    # 6. Ridge Regression (good baseline)
    ridge = Ridge(alpha=1.0, random_state=random_state)
    ridge_scores = cross_val_score(ridge, X, y, scoring=SMAPE_SCORER, cv=kfold, n_jobs=1, error_score=np.nan)
    ridge_smape = -float(np.nanmean(ridge_scores))
    if np.isfinite(ridge_smape):
        results['Ridge'] = ridge_smape
        print(f"Ridge SMAPE: {ridge_smape:.4f}")
    
    # 7. ElasticNet
    elastic = ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=random_state, max_iter=2000)
    elastic_scores = cross_val_score(elastic, X, y, scoring=SMAPE_SCORER, cv=kfold, n_jobs=1, error_score=np.nan)
    elastic_smape = -float(np.nanmean(elastic_scores))
    if np.isfinite(elastic_smape):
        results['ElasticNet'] = elastic_smape
        print(f"ElasticNet SMAPE: {elastic_smape:.4f}")
    
    # Find best model
    if results:
        best_model = min(results.keys(), key=lambda k: results[k])
        print(f"Best model: {best_model} with SMAPE: {results[best_model]:.4f}")
        return best_model, results
    else:
        return 'HGB', {'HGB': 0.5}  # fallback


def train_best_model(X: np.ndarray, y: np.ndarray, model_name: str, random_state: int = 42):
    """Train the best model with optimized hyperparameters"""
    print(f"Training {model_name}...")
    
    if model_name == 'HGB':
        model = HistGradientBoostingRegressor(
            max_iter=1000,
            learning_rate=0.1,
            max_depth=10,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=random_state,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
        )
    elif model_name == 'GBR':
        model = GradientBoostingRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=8,
            min_samples_leaf=10,
            subsample=0.8,
            random_state=random_state,
        )
    elif model_name == 'RandomForest':
        model = RandomForestRegressor(
            n_estimators=300,
            max_depth=15,
            min_samples_leaf=5,
            min_samples_split=10,
            max_features='sqrt',
            bootstrap=True,
            n_jobs=1,
            random_state=random_state,
        )
    elif model_name == 'ExtraTrees':
        model = ExtraTreesRegressor(
            n_estimators=300,
            max_depth=15,
            min_samples_leaf=5,
            min_samples_split=10,
            max_features='sqrt',
            bootstrap=True,
            n_jobs=1,
            random_state=random_state,
        )
    elif model_name == 'MLP':
        model = MLPRegressor(
            hidden_layer_sizes=(512, 256, 128),
            activation='relu',
            solver='adam',
            learning_rate_init=0.001,
            learning_rate='adaptive',
            max_iter=1000,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=random_state,
        )
    elif model_name == 'Ridge':
        model = Ridge(alpha=1.0, random_state=random_state)
    elif model_name == 'ElasticNet':
        model = ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=random_state, max_iter=2000)
    else:
        # Default to HGB
        model = HistGradientBoostingRegressor(
            max_iter=1000,
            learning_rate=0.1,
            max_depth=10,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=random_state,
        )
    
    model.fit(X, y)
    return model


def create_ensemble(models: Dict[str, any], X: np.ndarray) -> np.ndarray:
    """Create ensemble predictions from multiple models"""
    predictions = []
    weights = []
    
    # Weight models based on their expected performance
    model_weights = {
        'HGB': 0.3,
        'GBR': 0.25,
        'RandomForest': 0.2,
        'ExtraTrees': 0.15,
        'MLP': 0.05,
        'Ridge': 0.03,
        'ElasticNet': 0.02,
    }
    
    for name, model in models.items():
        pred = model.predict(X)
        predictions.append(pred)
        weights.append(model_weights.get(name, 0.1))
    
    # Normalize weights
    weights = np.array(weights)
    weights = weights / weights.sum()
    
    # Weighted average
    ensemble_pred = np.average(predictions, axis=0, weights=weights)
    return ensemble_pred
