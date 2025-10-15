import os
import argparse
import pandas as pd
import numpy as np
import torch
from datetime import datetime
import joblib

from embed_text import TextEmbedder
from advanced_features import AdvancedFeatureEngineer
from optimized_models import cv_models_optimized, train_best_model, create_ensemble, smape_np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--out', type=str, default='test_out_optimized.csv')
    parser.add_argument('--pca_text', type=int, default=128)
    parser.add_argument('--cv_splits', type=int, default=5)
    parser.add_argument('--force_model', type=str, default=None)
    args = parser.parse_args()
    
    # GPU detection
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"GPU detected: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    
    # Load data
    print("Loading data...")
    train_df = pd.read_csv(os.path.join(args.data_dir, 'train.csv'))
    test_df = pd.read_csv(os.path.join(args.data_dir, 'test.csv'))
    
    print(f"Train shape: {train_df.shape}, Test shape: {test_df.shape}")
    
    # Extract targets
    y_train = train_df['price'].values
    print(f"Price stats - Mean: {y_train.mean():.2f}, Median: {np.median(y_train):.2f}, Std: {y_train.std():.2f}")
    
    # Initialize text embedder
    print("Embedding text...")
    text_embedder = TextEmbedder()
    text_embeddings_train = text_embedder.encode(train_df['catalog_content'].tolist())
    text_embeddings_test = text_embedder.encode(test_df['catalog_content'].tolist())
    
    print(f"Text embeddings shape: {text_embeddings_train.shape}")
    
    # Apply PCA to text embeddings
    if args.pca_text > 0:
        from sklearn.decomposition import PCA
        pca = PCA(n_components=args.pca_text, random_state=42)
        text_embeddings_train = pca.fit_transform(text_embeddings_train)
        text_embeddings_test = pca.transform(text_embeddings_test)
        print(f"Text embeddings after PCA: {text_embeddings_train.shape}")
    
    # Advanced feature engineering
    print("Creating advanced features...")
    feature_engineer = AdvancedFeatureEngineer()
    
    # Fit on training data
    X_train = feature_engineer.fit_transform(train_df, text_embeddings_train)
    X_test = feature_engineer.transform(test_df, text_embeddings_test)
    
    print(f"Final feature matrix shape: {X_train.shape}")
    
    # Cross-validation
    if args.force_model:
        best_model_name = args.force_model
        print(f"Using forced model: {best_model_name}")
    else:
        best_model_name, cv_results = cv_models_optimized(X_train, y_train, cv_splits=args.cv_splits)
        print(f"CV Results: {cv_results}")
    
    # Train best model
    model = train_best_model(X_train, y_train, best_model_name)
    
    # Make predictions
    print("Making predictions...")
    y_pred = model.predict(X_test)
    
    # Ensure predictions are reasonable
    y_pred = np.clip(y_pred, 0.01, 10000)  # Clip to reasonable range
    
    print(f"Prediction stats - Mean: {y_pred.mean():.2f}, Median: {np.median(y_pred):.2f}, Std: {y_pred.std():.2f}")
    print(f"Prediction range: {y_pred.min():.2f} - {y_pred.max():.2f}")
    
    # Create submission
    submission = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': y_pred
    })
    
    # Save submission
    output_path = os.path.join(args.data_dir, args.out)
    submission.to_csv(output_path, index=False)
    print(f"Saved predictions to {output_path}")
    
    # Save model and feature engineer
    timestamp = datetime.now().strftime('%Y%m%dT%H%M%SZ')
    model_path = f'artifacts/checkpoints/model_{best_model_name}_{timestamp}.joblib'
    feature_path = f'artifacts/checkpoints/feature_engineer_{timestamp}.joblib'
    
    os.makedirs('artifacts/checkpoints', exist_ok=True)
    joblib.dump(model, model_path)
    feature_engineer.save(feature_path)
    
    print(f"Model saved to {model_path}")
    print(f"Feature engineer saved to {feature_path}")
    
    # Try ensemble if we have multiple models
    if not args.force_model:
        print("Training ensemble...")
        ensemble_models = {}
        
        # Train top 3 models for ensemble
        top_models = sorted(cv_results.keys(), key=lambda k: cv_results[k])[:3]
        for model_name in top_models:
            ensemble_models[model_name] = train_best_model(X_train, y_train, model_name)
        
        # Create ensemble predictions
        ensemble_pred = create_ensemble(ensemble_models, X_test)
        ensemble_pred = np.clip(ensemble_pred, 0.01, 10000)
        
        # Save ensemble submission
        ensemble_submission = pd.DataFrame({
            'sample_id': test_df['sample_id'],
            'price': ensemble_pred
        })
        
        ensemble_path = os.path.join(args.data_dir, args.out.replace('.csv', '_ensemble.csv'))
        ensemble_submission.to_csv(ensemble_path, index=False)
        print(f"Saved ensemble predictions to {ensemble_path}")
        
        print(f"Ensemble prediction stats - Mean: {ensemble_pred.mean():.2f}, Median: {np.median(ensemble_pred):.2f}")


if __name__ == '__main__':
    main()
