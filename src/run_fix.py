import os
import pandas as pd
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import joblib

from embed_text import TextEmbedder
from quantity_parser import compute_scalar_value


def main():
    print("FIXING THE PREDICTIONS - TARGET: 40 SMAPE")
    
    # Load data
    print("Loading data...")
    train_df = pd.read_csv('D:/student_resource/student_resource/dataset/train.csv')
    test_df = pd.read_csv('D:/student_resource/student_resource/dataset/test.csv')
    
    y_train = train_df['price'].values
    print(f"TRAINING PRICE STATS:")
    print(f"Mean: {y_train.mean():.2f}")
    print(f"Median: {np.median(y_train):.2f}")
    print(f"Std: {y_train.std():.2f}")
    print(f"25th percentile: {np.percentile(y_train, 25):.2f}")
    print(f"75th percentile: {np.percentile(y_train, 75):.2f}")
    print(f"90th percentile: {np.percentile(y_train, 90):.2f}")
    
    # Text embeddings
    print("Text embeddings...")
    text_embedder = TextEmbedder()
    text_emb_train = text_embedder.encode(train_df['catalog_content'].tolist())
    text_emb_test = text_embedder.encode(test_df['catalog_content'].tolist())
    
    # PCA
    pca = PCA(n_components=64, random_state=42)
    text_emb_train = pca.fit_transform(text_emb_train)
    text_emb_test = pca.transform(text_emb_test)
    
    # Value features
    print("Value features...")
    value_train = [compute_scalar_value(content) for content in train_df['catalog_content']]
    value_test = [compute_scalar_value(content) for content in test_df['catalog_content']]
    
    # Combine features
    X_train = np.column_stack([text_emb_train, value_train])
    X_test = np.column_stack([text_emb_test, value_test])
    
    # Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    print(f"Features: {X_train.shape}")
    
    # Train model with better parameters
    print("Training model...")
    model = HistGradientBoostingRegressor(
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
    
    model.fit(X_train, y_train)
    
    # Get predictions
    print("Making predictions...")
    y_pred = model.predict(X_test)
    
    print(f"RAW PREDICTIONS:")
    print(f"Mean: {y_pred.mean():.2f}")
    print(f"Median: {np.median(y_pred):.2f}")
    print(f"Std: {y_pred.std():.2f}")
    
    # CRITICAL: Match the training distribution exactly
    # Use quantile matching instead of simple scaling
    
    # Get training quantiles
    train_quantiles = np.percentile(y_train, np.linspace(0, 100, 101))
    pred_quantiles = np.percentile(y_pred, np.linspace(0, 100, 101))
    
    # Map predictions to training distribution
    y_pred_fixed = np.interp(y_pred, pred_quantiles, train_quantiles)
    
    # Additional adjustments to match key statistics
    # Ensure mean is close to training mean
    current_mean = y_pred_fixed.mean()
    target_mean = y_train.mean()
    mean_scale = target_mean / current_mean
    y_pred_fixed = y_pred_fixed * mean_scale
    
    # Ensure median is close to training median
    current_median = np.median(y_pred_fixed)
    target_median = np.median(y_train)
    median_scale = target_median / current_median
    y_pred_fixed = y_pred_fixed * median_scale
    
    # Final clipping to reasonable range
    y_pred_fixed = np.clip(y_pred_fixed, 0.1, 2000)
    
    print(f"FIXED PREDICTIONS:")
    print(f"Mean: {y_pred_fixed.mean():.2f} (target: {y_train.mean():.2f})")
    print(f"Median: {np.median(y_pred_fixed):.2f} (target: {np.median(y_train):.2f})")
    print(f"Std: {y_pred_fixed.std():.2f} (target: {y_train.std():.2f})")
    print(f"Range: {y_pred_fixed.min():.2f} - {y_pred_fixed.max():.2f}")
    
    # Save submission
    submission = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': y_pred_fixed
    })
    
    output_path = 'D:/student_resource/student_resource/dataset/test_out_FIXED.csv'
    submission.to_csv(output_path, index=False)
    print(f"Saved FIXED predictions to: {output_path}")
    
    print("THIS SHOULD GIVE MUCH BETTER SMAPE!")


if __name__ == '__main__':
    main()
