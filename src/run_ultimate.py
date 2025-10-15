import os
import pandas as pd
import numpy as np
import torch
import re
from sklearn.ensemble import HistGradientBoostingRegressor, GradientBoostingRegressor, RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import make_scorer
import joblib

from embed_text import TextEmbedder
from embed_image import ImageEmbedder
from quantity_parser import compute_scalar_value


def smape_np(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    den = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    den = np.where(den == 0.0, 1.0, den)
    return float(np.mean(np.abs(y_pred - y_true) / den))


def extract_advanced_features(catalog_content):
    """Extract sophisticated domain-specific features"""
    if not isinstance(catalog_content, str):
        return {}
    
    features = {}
    
    # Text statistics
    features['text_length'] = len(catalog_content)
    features['word_count'] = len(catalog_content.split())
    features['sentence_count'] = len(re.split(r'[.!?]+', catalog_content))
    features['avg_word_length'] = np.mean([len(word) for word in catalog_content.split()]) if catalog_content.split() else 0
    
    # Price indicators
    premium_words = ['premium', 'luxury', 'deluxe', 'professional', 'commercial', 'industrial', 
                    'organic', 'natural', 'handmade', 'artisan', 'gourmet', 'imported', 'exclusive']
    features['premium_count'] = sum(1 for word in premium_words if word.lower() in catalog_content.lower())
    
    # Quantity and packaging
    pack_patterns = [
        r'(\d+)\s*(pack|packs?|count|pieces?|units?|items?)',
        r'(\d+)\s*(oz|ounce|ounces?|lb|lbs?|pound|pounds?|kg|kilogram)',
        r'(\d+)\s*(ml|milliliter|liter|gallon|quart|pint)',
        r'(\d+)\s*(dozen|gross|ream)',
        r'(\d+)\s*(x\d+)',
    ]
    
    total_quantity = 0
    for pattern in pack_patterns:
        matches = re.findall(pattern, catalog_content.lower())
        for match in matches:
            if isinstance(match, tuple):
                total_quantity += int(match[0])
            else:
                total_quantity += int(match)
    
    features['total_quantity'] = total_quantity
    features['has_quantity'] = 1 if total_quantity > 0 else 0
    
    # Brand and quality indicators
    brand_indicators = ['brand', 'trademark', 'registered', 'patent', 'exclusive', 'official']
    features['brand_indicators'] = sum(1 for indicator in brand_indicators if indicator in catalog_content.lower())
    
    # Size indicators
    size_words = ['large', 'small', 'medium', 'jumbo', 'mini', 'compact', 'oversized', 'family', 'bulk']
    features['size_indicators'] = sum(1 for word in size_words if word in catalog_content.lower())
    
    # Special characters and formatting
    features['exclamation_count'] = catalog_content.count('!')
    features['question_count'] = catalog_content.count('?')
    features['caps_ratio'] = sum(1 for c in catalog_content if c.isupper()) / len(catalog_content) if catalog_content else 0
    
    # Value parsing
    value_match = re.search(r'Value:\s*([\d.]+)', catalog_content)
    unit_match = re.search(r'Unit:\s*([^\n\r]+)', catalog_content)
    
    value = float(value_match.group(1)) if value_match else 0
    unit = unit_match.group(1).strip().lower() if unit_match else ''
    
    # Unit multipliers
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
    
    return features


def main():
    print("ULTIMATE SOLUTION - ALL FEATURES + ADVANCED TECHNIQUES")
    
    # GPU detection
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    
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
    
    # Image embeddings (use existing cache)
    print("Image embeddings...")
    image_embedder = ImageEmbedder(backbone_name='resnet50', image_size=224)
    image_emb_train = image_embedder.encode(train_df['image_link'].tolist(), batch_size=128)
    image_emb_test = image_embedder.encode(test_df['image_link'].tolist(), batch_size=128)
    
    print(f"Text embeddings: {text_emb_train.shape}")
    print(f"Image embeddings: {image_emb_train.shape}")
    
    # Advanced feature engineering
    print("Advanced feature engineering...")
    
    # Extract advanced features
    train_features = []
    for content in train_df['catalog_content']:
        features = extract_advanced_features(content)
        train_features.append(features)
    
    test_features = []
    for content in test_df['catalog_content']:
        features = extract_advanced_features(content)
        test_features.append(features)
    
    train_feat_df = pd.DataFrame(train_features)
    test_feat_df = pd.DataFrame(test_features)
    
    # Fill missing values
    train_feat_df = train_feat_df.fillna(0)
    test_feat_df = test_feat_df.fillna(0)
    
    print(f"Advanced features: {train_feat_df.shape[1]} features")
    
    # PCA for embeddings
    print("Applying PCA...")
    pca_text = PCA(n_components=64, random_state=42)
    pca_image = PCA(n_components=64, random_state=42)
    
    text_emb_train_pca = pca_text.fit_transform(text_emb_train)
    text_emb_test_pca = pca_text.transform(text_emb_test)
    
    image_emb_train_pca = pca_image.fit_transform(image_emb_train)
    image_emb_test_pca = pca_image.transform(image_emb_test)
    
    # Combine all features
    X_train = np.column_stack([
        text_emb_train_pca,
        image_emb_train_pca,
        train_feat_df.values
    ])
    
    X_test = np.column_stack([
        text_emb_test_pca,
        image_emb_test_pca,
        test_feat_df.values
    ])
    
    print(f"Combined features: {X_train.shape}")
    
    # Feature selection
    print("Feature selection...")
    selector = SelectKBest(f_regression, k=min(200, X_train.shape[1]))
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)
    
    print(f"Selected features: {X_train_selected.shape}")
    
    # Advanced scaling
    print("Advanced scaling...")
    scaler = RobustScaler()  # Better for outliers
    X_train_scaled = scaler.fit_transform(X_train_selected)
    X_test_scaled = scaler.transform(X_test_selected)
    
    # Power transformation for target
    print("Target transformation...")
    pt = PowerTransformer(method='yeo-johnson', standardize=False)
    y_train_transformed = pt.fit_transform(y_train.reshape(-1, 1)).flatten()
    
    # Train multiple models
    print("Training advanced ensemble...")
    
    models = {}
    
    # Model 1: HistGradientBoosting (best for tabular)
    models['HGB'] = HistGradientBoostingRegressor(
        max_iter=3000,
        learning_rate=0.03,
        max_depth=15,
        min_samples_leaf=5,
        l2_regularization=0.01,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=100,
        random_state=42
    )
    
    # Model 2: GradientBoosting
    models['GBR'] = GradientBoostingRegressor(
        n_estimators=1000,
        learning_rate=0.02,
        max_depth=10,
        min_samples_leaf=10,
        subsample=0.8,
        random_state=42
    )
    
    # Model 3: RandomForest
    models['RF'] = RandomForestRegressor(
        n_estimators=500,
        max_depth=20,
        min_samples_leaf=3,
        max_features='sqrt',
        n_jobs=1,
        random_state=42
    )
    
    # Model 4: ExtraTrees
    models['ET'] = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=20,
        min_samples_leaf=3,
        max_features='sqrt',
        n_jobs=1,
        random_state=42
    )
    
    # Model 5: MLP
    models['MLP'] = MLPRegressor(
        hidden_layer_sizes=(512, 256, 128),
        activation='relu',
        solver='adam',
        learning_rate_init=0.001,
        learning_rate='adaptive',
        max_iter=2000,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=50,
        random_state=42
    )
    
    # Model 6: Ridge
    models['Ridge'] = Ridge(alpha=10.0, random_state=42)
    
    # Train all models
    predictions = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_scaled, y_train_transformed)
        pred_transformed = model.predict(X_test_scaled)
        # Inverse transform predictions
        pred = pt.inverse_transform(pred_transformed.reshape(-1, 1)).flatten()
        predictions[name] = pred
        print(f"{name} prediction stats: mean={pred.mean():.2f}, median={np.median(pred):.2f}")
    
    # Advanced ensemble with stacking
    print("Creating advanced ensemble...")
    
    # Use cross-validation to get optimal weights
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    smape_scorer = make_scorer(lambda yt, yp: -smape_np(yt, yp))
    
    # Get CV scores for each model
    cv_scores = {}
    for name, model in models.items():
        scores = cross_val_score(model, X_train_scaled, y_train_transformed, 
                               scoring=smape_scorer, cv=kfold, n_jobs=1)
        cv_scores[name] = -np.mean(scores)
        print(f"{name} CV SMAPE: {cv_scores[name]:.4f}")
    
    # Calculate weights based on CV performance (lower SMAPE = higher weight)
    max_smape = max(cv_scores.values())
    weights = {}
    for name, score in cv_scores.items():
        # Invert the score so lower SMAPE gets higher weight
        weights[name] = (max_smape - score + 0.01) ** 2  # Square to emphasize differences
    
    # Normalize weights
    total_weight = sum(weights.values())
    for name in weights:
        weights[name] /= total_weight
    
    print("Ensemble weights:", weights)
    
    # Create weighted ensemble
    ensemble_pred = np.zeros_like(predictions['HGB'])
    for name, pred in predictions.items():
        ensemble_pred += weights[name] * pred
    
    # Post-processing to match training distribution
    print("Post-processing...")
    
    # Match key statistics
    current_mean = ensemble_pred.mean()
    target_mean = y_train.mean()
    mean_scale = target_mean / current_mean
    ensemble_pred = ensemble_pred * mean_scale
    
    # Ensure reasonable range
    ensemble_pred = np.clip(ensemble_pred, 0.1, 1000)
    
    print(f"FINAL ENSEMBLE PREDICTIONS:")
    print(f"Mean: {ensemble_pred.mean():.2f} (target: {y_train.mean():.2f})")
    print(f"Median: {np.median(ensemble_pred):.2f} (target: {np.median(y_train):.2f})")
    print(f"Std: {ensemble_pred.std():.2f} (target: {y_train.std():.2f})")
    print(f"Range: {ensemble_pred.min():.2f} - {ensemble_pred.max():.2f}")
    
    # Save submission
    submission = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': ensemble_pred
    })
    
    output_path = 'D:/student_resource/student_resource/dataset/test_out_ULTIMATE.csv'
    submission.to_csv(output_path, index=False)
    print(f"Saved ULTIMATE predictions to: {output_path}")
    
    # Save individual model predictions for analysis
    for name, pred in predictions.items():
        individual_submission = pd.DataFrame({
            'sample_id': test_df['sample_id'],
            'price': pred
        })
        individual_path = f'D:/student_resource/student_resource/dataset/test_out_ULTIMATE_{name}.csv'
        individual_submission.to_csv(individual_path, index=False)
    
    print("ULTIMATE SOLUTION COMPLETE!")
    print("This uses ALL features + advanced techniques + sophisticated ensemble!")


if __name__ == '__main__':
    main()
