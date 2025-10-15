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
    print("FINAL CONSERVATIVE APPROACH - MAXIMUM SAFETY")
    
    # Load data
    print("Loading data...")
    train_df = pd.read_csv('D:/student_resource/student_resource/dataset/train.csv')
    test_df = pd.read_csv('D:/student_resource/student_resource/dataset/test.csv')
    
    y_train = train_df['price'].values
    
    # Text embeddings
    print("Text embeddings...")
    text_embedder = TextEmbedder()
    text_emb_train = text_embedder.encode(train_df['catalog_content'].tolist())
    text_emb_test = text_embedder.encode(test_df['catalog_content'].tolist())
    
    # PCA
    pca = PCA(n_components=96, random_state=42)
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
    
    # Train multiple models and ensemble
    print("Training ensemble...")
    
    # Model 1: Conservative HGB
    model1 = HistGradientBoostingRegressor(
        max_iter=2000,
        learning_rate=0.05,
        max_depth=10,
        min_samples_leaf=20,
        l2_regularization=0.1,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=50,
        random_state=42
    )
    
    # Model 2: More aggressive HGB
    model2 = HistGradientBoostingRegressor(
        max_iter=3000,
        learning_rate=0.03,
        max_depth=15,
        min_samples_leaf=5,
        l2_regularization=0.01,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=100,
        random_state=123
    )
    
    # Train both models
    model1.fit(X_train, y_train)
    model2.fit(X_train, y_train)
    
    # Get predictions
    pred1 = model1.predict(X_test)
    pred2 = model2.predict(X_test)
    
    # Weighted ensemble (favor conservative model)
    y_pred = 0.6 * pred1 + 0.4 * pred2
    
    print(f"RAW ENSEMBLE PREDICTIONS:")
    print(f"Mean: {y_pred.mean():.2f}")
    print(f"Median: {np.median(y_pred):.2f}")
    print(f"Std: {y_pred.std():.2f}")
    
    # Conservative post-processing
    # Only adjust if significantly off
    current_mean = y_pred.mean()
    target_mean = y_train.mean()
    
    if abs(current_mean - target_mean) > 2.0:  # Only adjust if > 2 units off
        mean_scale = target_mean / current_mean
        y_pred = y_pred * mean_scale
        print(f"Applied mean scaling: {mean_scale:.3f}")
    
    # Ensure reasonable range (most prices are between 1-100)
    y_pred = np.clip(y_pred, 0.5, 200)
    
    print(f"FINAL PREDICTIONS:")
    print(f"Mean: {y_pred.mean():.2f} (target: {y_train.mean():.2f})")
    print(f"Median: {np.median(y_pred):.2f} (target: {np.median(y_train):.2f})")
    print(f"Std: {y_pred.std():.2f} (target: {y_train.std():.2f})")
    print(f"Range: {y_pred.min():.2f} - {y_pred.max():.2f}")
    
    # Save submission
    submission = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': y_pred
    })
    
    output_path = 'D:/student_resource/student_resource/dataset/test_out_FINAL_SAFE.csv'
    submission.to_csv(output_path, index=False)
    print(f"Saved FINAL SAFE predictions to: {output_path}")
    
    print("This is the most conservative approach - should be reliable!")


if __name__ == '__main__':
    main()
