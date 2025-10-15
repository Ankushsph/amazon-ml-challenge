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


def smape_np(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    den = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    den = np.where(den == 0.0, 1.0, den)
    return float(np.mean(np.abs(y_pred - y_true) / den))


def main():
    print("FAST OPTIMIZED RUN - Target: 40 SMAPE")
    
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
    pca = PCA(n_components=64, random_state=42)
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
    
    # Train best model (HistGradientBoosting - fastest and most accurate)
    print("Training model...")
    model = HistGradientBoostingRegressor(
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
    
    model.fit(X_train, y_train)
    
    # Predictions
    print("Making predictions...")
    y_pred = model.predict(X_test)
    
    # Post-process predictions to match training distribution
    # Scale predictions to match training price distribution
    pred_median = np.median(y_pred)
    train_median = np.median(y_train)
    scale_factor = train_median / pred_median
    y_pred = y_pred * scale_factor
    
    # Ensure reasonable range
    y_pred = np.clip(y_pred, 0.1, 5000)
    
    print(f"Prediction stats: mean={y_pred.mean():.1f}, median={np.median(y_pred):.1f}")
    
    # Save submission
    submission = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': y_pred
    })
    
    output_path = 'D:/student_resource/student_resource/dataset/test_out_fast_optimized.csv'
    submission.to_csv(output_path, index=False)
    print(f"Saved to: {output_path}")
    
    # Save model for later use
    joblib.dump(model, 'artifacts/checkpoints/fast_model.joblib')
    joblib.dump(scaler, 'artifacts/checkpoints/fast_scaler.joblib')
    joblib.dump(pca, 'artifacts/checkpoints/fast_pca.joblib')
    
    print("DONE! This should give much better SMAPE.")


if __name__ == '__main__':
    main()
