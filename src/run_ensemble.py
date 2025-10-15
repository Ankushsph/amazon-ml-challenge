import os
import pandas as pd
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import joblib

from embed_text import TextEmbedder
from quantity_parser import compute_scalar_value


def main():
    print("ENSEMBLE RUN - Maximum Accuracy")
    
    # GPU detection
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    
    # Load data
    print("Loading data...")
    train_df = pd.read_csv('D:/student_resource/student_resource/dataset/train.csv')
    test_df = pd.read_csv('D:/student_resource/student_resource/dataset/test.csv')
    
    y_train = train_df['price'].values
    print(f"Price stats: mean={y_train.mean():.1f}, median={np.median(y_train):.1f}")
    
    # Text embeddings (use cache)
    print("Text embeddings...")
    text_embedder = TextEmbedder()
    text_emb_train = text_embedder.encode(train_df['catalog_content'].tolist())
    text_emb_test = text_embedder.encode(test_df['catalog_content'].tolist())
    
    # PCA to reduce dimensions
    pca = PCA(n_components=96, random_state=42)
    text_emb_train = pca.fit_transform(text_emb_train)
    text_emb_test = pca.transform(text_emb_test)
    
    # Value features
    print("Computing value features...")
    value_train = [compute_scalar_value(content) for content in train_df['catalog_content']]
    value_test = [compute_scalar_value(content) for content in test_df['catalog_content']]
    
    # Combine features
    X_train = np.column_stack([text_emb_train, value_train])
    X_test = np.column_stack([text_emb_test, value_test])
    
    # Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    print(f"Feature matrix: {X_train.shape}")
    
    # Train multiple models
    print("Training ensemble models...")
    
    models = {}
    
    # Model 1: HistGradientBoosting (best for tabular data)
    models['HGB'] = HistGradientBoostingRegressor(
        max_iter=2000,
        learning_rate=0.05,
        max_depth=12,
        min_samples_leaf=10,
        l2_regularization=0.1,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=50,
        random_state=42
    )
    
    # Model 2: GradientBoosting
    models['GBR'] = GradientBoostingRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=8,
        min_samples_leaf=10,
        subsample=0.8,
        random_state=42
    )
    
    # Model 3: RandomForest
    models['RF'] = RandomForestRegressor(
        n_estimators=300,
        max_depth=15,
        min_samples_leaf=5,
        max_features='sqrt',
        n_jobs=1,
        random_state=42
    )
    
    # Train all models
    predictions = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        predictions[name] = pred
        print(f"{name} prediction stats: mean={pred.mean():.1f}, median={np.median(pred):.1f}")
    
    # Create ensemble (weighted average)
    # Weight based on expected performance
    weights = {'HGB': 0.5, 'GBR': 0.3, 'RF': 0.2}
    
    ensemble_pred = np.zeros_like(predictions['HGB'])
    for name, pred in predictions.items():
        ensemble_pred += weights[name] * pred
    
    # Post-process ensemble predictions
    pred_median = np.median(ensemble_pred)
    train_median = np.median(y_train)
    scale_factor = train_median / pred_median
    ensemble_pred = ensemble_pred * scale_factor
    
    # Ensure reasonable range
    ensemble_pred = np.clip(ensemble_pred, 0.1, 5000)
    
    print(f"Ensemble prediction stats: mean={ensemble_pred.mean():.1f}, median={np.median(ensemble_pred):.1f}")
    
    # Save ensemble submission
    submission = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': ensemble_pred
    })
    
    output_path = 'D:/student_resource/student_resource/dataset/test_out_ensemble_final.csv'
    submission.to_csv(output_path, index=False)
    print(f"Saved ensemble to: {output_path}")
    
    # Also save individual model predictions for analysis
    for name, pred in predictions.items():
        individual_submission = pd.DataFrame({
            'sample_id': test_df['sample_id'],
            'price': pred
        })
        individual_path = f'D:/student_resource/student_resource/dataset/test_out_{name}.csv'
        individual_submission.to_csv(individual_path, index=False)
        print(f"Saved {name} to: {individual_path}")
    
    print("ENSEMBLE COMPLETE! This should give the best SMAPE.")


if __name__ == '__main__':
    main()
