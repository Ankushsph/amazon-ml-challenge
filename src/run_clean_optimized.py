import os
import pandas as pd
import numpy as np
import torch
import re
from sklearn.ensemble import HistGradientBoostingRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import make_scorer
import joblib

from embed_text import TextEmbedder
from quantity_parser import compute_scalar_value


def smape_np(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    den = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    den = np.where(den == 0.0, 1.0, den)
    return float(np.mean(np.abs(y_pred - y_true) / den))


def extract_smart_features(catalog_content):
    """Extract intelligent domain-specific features"""
    if not isinstance(catalog_content, str):
        return {}
    
    features = {}
    
    # Basic text features
    features['text_length'] = len(catalog_content)
    features['word_count'] = len(catalog_content.split())
    features['sentence_count'] = len(re.split(r'[.!?]+', catalog_content))
    features['avg_word_length'] = np.mean([len(word) for word in catalog_content.split()]) if catalog_content.split() else 0
    
    # Premium/luxury indicators (strong price predictors)
    premium_words = ['premium', 'luxury', 'deluxe', 'professional', 'commercial', 'industrial', 
                    'organic', 'natural', 'handmade', 'artisan', 'gourmet', 'imported', 'exclusive',
                    'designer', 'branded', 'authentic', 'certified', 'award-winning']
    features['premium_score'] = sum(1 for word in premium_words if word.lower() in catalog_content.lower())
    
    # Quantity and packaging analysis
    pack_patterns = [
        r'(\d+)\s*(pack|packs?|count|pieces?|units?|items?)',
        r'(\d+)\s*(oz|ounce|ounces?|lb|lbs?|pound|pounds?|kg|kilogram)',
        r'(\d+)\s*(ml|milliliter|liter|gallon|quart|pint)',
        r'(\d+)\s*(dozen|gross|ream)',
        r'(\d+)\s*(x\d+)',
    ]
    
    total_quantity = 0
    pack_count = 0
    for pattern in pack_patterns:
        matches = re.findall(pattern, catalog_content.lower())
        for match in matches:
            if isinstance(match, tuple):
                total_quantity += int(match[0])
                pack_count += 1
            else:
                total_quantity += int(match)
                pack_count += 1
    
    features['total_quantity'] = total_quantity
    features['pack_count'] = pack_count
    features['has_quantity'] = 1 if total_quantity > 0 else 0
    features['is_bulk'] = 1 if total_quantity > 50 else 0
    
    # Brand and quality indicators
    brand_indicators = ['brand', 'trademark', 'registered', 'patent', 'exclusive', 'official', 'licensed']
    features['brand_score'] = sum(1 for indicator in brand_indicators if indicator in catalog_content.lower())
    
    # Size indicators
    size_words = ['large', 'small', 'medium', 'jumbo', 'mini', 'compact', 'oversized', 'family', 'bulk', 'mega']
    features['size_score'] = sum(1 for word in size_words if word in catalog_content.lower())
    
    # Special formatting (indicates marketing effort = higher price)
    features['exclamation_count'] = catalog_content.count('!')
    features['question_count'] = catalog_content.count('?')
    features['caps_ratio'] = sum(1 for c in catalog_content if c.isupper()) / len(catalog_content) if catalog_content else 0
    features['has_bullet_points'] = 1 if 'bullet point' in catalog_content.lower() else 0
    
    # Value parsing with smart logic
    value_match = re.search(r'Value:\s*([\d.]+)', catalog_content)
    unit_match = re.search(r'Unit:\s*([^\n\r]+)', catalog_content)
    
    value = float(value_match.group(1)) if value_match else 0
    unit = unit_match.group(1).strip().lower() if unit_match else ''
    
    # Smart unit multipliers
    unit_multipliers = {
        'dozen': 12, 'gross': 144, 'ream': 500,
        'lb': 16, 'pound': 16, 'lbs': 16, 'pounds': 16,
        'kg': 35.274, 'kilogram': 35.274, 'kilograms': 35.274,
        'gallon': 128, 'gallons': 128,
        'liter': 33.814, 'liters': 33.814, 'l': 33.814,
        'quart': 32, 'quarts': 32,
        'pint': 16, 'pints': 16,
    }
    
    unit_multiplier = unit_multipliers.get(unit, 1)
    computed_value = value * unit_multiplier
    
    features['value'] = value
    features['unit_multiplier'] = unit_multiplier
    features['computed_value'] = computed_value
    features['has_unit'] = 1 if unit else 0
    features['is_dozen'] = 1 if 'dozen' in unit else 0
    features['is_gross'] = 1 if 'gross' in unit else 0
    features['is_weight'] = 1 if any(w in unit for w in ['lb', 'pound', 'kg', 'kilogram', 'oz', 'ounce']) else 0
    features['is_volume'] = 1 if any(w in unit for w in ['gallon', 'liter', 'quart', 'pint', 'ml']) else 0
    
    # Price range indicators
    features['likely_cheap'] = 1 if any(word in catalog_content.lower() for word in ['basic', 'simple', 'standard', 'regular']) else 0
    features['likely_expensive'] = 1 if any(word in catalog_content.lower() for word in ['premium', 'luxury', 'deluxe', 'professional']) else 0
    
    return features


def main():
    print("CLEAN OPTIMIZED SOLUTION - TARGET: 20-30 SMAPE")
    
    # Load data
    print("Loading data...")
    train_df = pd.read_csv('D:/student_resource/student_resource/dataset/train.csv')
    test_df = pd.read_csv('D:/student_resource/student_resource/dataset/test.csv')
    
    y_train = train_df['price'].values
    print(f"Training price stats: mean={y_train.mean():.2f}, median={np.median(y_train):.2f}, std={y_train.std():.2f}")
    
    # Text embeddings
    print("Text embeddings...")
    text_embedder = TextEmbedder()
    text_emb_train = text_embedder.encode(train_df['catalog_content'].tolist())
    text_emb_test = text_embedder.encode(test_df['catalog_content'].tolist())
    
    # PCA for text embeddings
    print("Applying PCA to text embeddings...")
    pca_text = PCA(n_components=128, random_state=42)
    text_emb_train_pca = pca_text.fit_transform(text_emb_train)
    text_emb_test_pca = pca_text.transform(text_emb_test)
    
    # Smart feature engineering
    print("Smart feature engineering...")
    
    train_features = []
    for content in train_df['catalog_content']:
        features = extract_smart_features(content)
        train_features.append(features)
    
    test_features = []
    for content in test_df['catalog_content']:
        features = extract_smart_features(content)
        test_features.append(features)
    
    train_feat_df = pd.DataFrame(train_features)
    test_feat_df = pd.DataFrame(test_features)
    
    # Fill missing values
    train_feat_df = train_feat_df.fillna(0)
    test_feat_df = test_feat_df.fillna(0)
    
    print(f"Smart features: {train_feat_df.shape[1]} features")
    
    # Combine all features
    X_train = np.column_stack([text_emb_train_pca, train_feat_df.values])
    X_test = np.column_stack([text_emb_test_pca, test_feat_df.values])
    
    print(f"Combined features: {X_train.shape}")
    
    # Feature selection
    print("Feature selection...")
    selector = SelectKBest(f_regression, k=min(150, X_train.shape[1]))
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)
    
    print(f"Selected features: {X_train_selected.shape}")
    
    # Robust scaling
    print("Scaling features...")
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train_selected)
    X_test_scaled = scaler.transform(X_test_selected)
    
    # Train optimized ensemble
    print("Training optimized ensemble...")
    
    models = {}
    
    # Model 1: Optimized HistGradientBoosting
    models['HGB'] = HistGradientBoostingRegressor(
        max_iter=5000,
        learning_rate=0.02,
        max_depth=20,
        min_samples_leaf=3,
        l2_regularization=0.001,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=200,
        random_state=42
    )
    
    # Model 2: Optimized GradientBoosting
    models['GBR'] = GradientBoostingRegressor(
        n_estimators=2000,
        learning_rate=0.01,
        max_depth=12,
        min_samples_leaf=5,
        subsample=0.8,
        random_state=42
    )
    
    # Model 3: Optimized RandomForest
    models['RF'] = RandomForestRegressor(
        n_estimators=1000,
        max_depth=25,
        min_samples_leaf=2,
        max_features='sqrt',
        n_jobs=1,
        random_state=42
    )
    
    # Model 4: Optimized MLP
    models['MLP'] = MLPRegressor(
        hidden_layer_sizes=(1024, 512, 256),
        activation='relu',
        solver='adam',
        learning_rate_init=0.0005,
        learning_rate='adaptive',
        max_iter=3000,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=100,
        random_state=42
    )
    
    # Model 5: Ridge with regularization
    models['Ridge'] = Ridge(alpha=1.0, random_state=42)
    
    # Train all models
    predictions = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_scaled, y_train)
        pred = model.predict(X_test_scaled)
        predictions[name] = pred
        print(f"{name} prediction stats: mean={pred.mean():.2f}, median={np.median(pred):.2f}")
    
    # Smart ensemble with cross-validation weights
    print("Creating smart ensemble...")
    
    # Get CV scores for weighting
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    smape_scorer = make_scorer(lambda yt, yp: -smape_np(yt, yp))
    
    cv_scores = {}
    for name, model in models.items():
        scores = cross_val_score(model, X_train_scaled, y_train, 
                               scoring=smape_scorer, cv=kfold, n_jobs=1)
        cv_scores[name] = -np.mean(scores)
        print(f"{name} CV SMAPE: {cv_scores[name]:.4f}")
    
    # Calculate smart weights (lower SMAPE = higher weight)
    max_smape = max(cv_scores.values())
    weights = {}
    for name, score in cv_scores.items():
        # Exponential weighting to emphasize good models
        weights[name] = np.exp(-(score - min(cv_scores.values())) * 10)
    
    # Normalize weights
    total_weight = sum(weights.values())
    for name in weights:
        weights[name] /= total_weight
    
    print("Smart ensemble weights:", {k: f"{v:.3f}" for k, v in weights.items()})
    
    # Create weighted ensemble
    ensemble_pred = np.zeros_like(predictions['HGB'])
    for name, pred in predictions.items():
        ensemble_pred += weights[name] * pred
    
    # Smart post-processing
    print("Smart post-processing...")
    
    # Match training distribution more precisely
    current_mean = ensemble_pred.mean()
    target_mean = y_train.mean()
    mean_scale = target_mean / current_mean
    ensemble_pred = ensemble_pred * mean_scale
    
    # Ensure predictions are in reasonable range
    ensemble_pred = np.clip(ensemble_pred, 0.1, 500)
    
    print(f"FINAL SMART PREDICTIONS:")
    print(f"Mean: {ensemble_pred.mean():.2f} (target: {y_train.mean():.2f})")
    print(f"Median: {np.median(ensemble_pred):.2f} (target: {np.median(y_train):.2f})")
    print(f"Std: {ensemble_pred.std():.2f} (target: {y_train.std():.2f})")
    print(f"Range: {ensemble_pred.min():.2f} - {ensemble_pred.max():.2f}")
    
    # Save submission
    submission = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': ensemble_pred
    })
    
    output_path = 'D:/student_resource/student_resource/dataset/test_out_CLEAN_OPTIMIZED.csv'
    submission.to_csv(output_path, index=False)
    print(f"Saved CLEAN OPTIMIZED predictions to: {output_path}")
    
    print("CLEAN OPTIMIZED SOLUTION COMPLETE!")
    print("This should achieve 20-30 SMAPE!")


if __name__ == '__main__':
    main()
