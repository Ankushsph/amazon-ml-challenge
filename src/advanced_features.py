import re
import numpy as np
import pandas as pd
from typing import List, Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer
import joblib


class AdvancedFeatureEngineer:
    def __init__(self):
        self.text_vectorizer = None
        self.scaler = None
        self.price_scaler = None
        self.feature_names = []
        
    def extract_text_features(self, catalog_content: str) -> Dict[str, float]:
        """Extract sophisticated text-based features"""
        if not isinstance(catalog_content, str):
            return {}
            
        features = {}
        
        # Basic text stats
        features['text_length'] = len(catalog_content)
        features['word_count'] = len(catalog_content.split())
        features['sentence_count'] = len(re.split(r'[.!?]+', catalog_content))
        features['avg_word_length'] = np.mean([len(word) for word in catalog_content.split()]) if catalog_content.split() else 0
        
        # Price-related keywords
        price_keywords = ['premium', 'luxury', 'deluxe', 'professional', 'commercial', 'industrial', 
                         'organic', 'natural', 'handmade', 'artisan', 'gourmet', 'imported']
        features['price_keyword_count'] = sum(1 for keyword in price_keywords if keyword.lower() in catalog_content.lower())
        
        # Quantity indicators
        quantity_patterns = [
            r'(\d+)\s*(pack|packs?|count|pieces?|units?|items?)',
            r'(\d+)\s*(oz|ounce|ounces?|lb|lbs?|pound|pounds?|kg|kilogram)',
            r'(\d+)\s*(ml|milliliter|liter|gallon|quart|pint)',
            r'(\d+)\s*(dozen|gross|ream)',
            r'(\d+)\s*(x\d+)',  # like "12x8"
        ]
        
        total_quantity = 0
        for pattern in quantity_patterns:
            matches = re.findall(pattern, catalog_content.lower())
            for match in matches:
                if isinstance(match, tuple):
                    total_quantity += int(match[0])
                else:
                    total_quantity += int(match)
        
        features['total_quantity'] = total_quantity
        features['has_quantity'] = 1 if total_quantity > 0 else 0
        
        # Brand indicators
        brand_indicators = ['brand', 'trademark', 'registered', 'patent', 'exclusive']
        features['brand_indicators'] = sum(1 for indicator in brand_indicators if indicator in catalog_content.lower())
        
        # Quality indicators
        quality_words = ['high quality', 'premium', 'superior', 'excellent', 'outstanding', 'top rated']
        features['quality_indicators'] = sum(1 for word in quality_words if word in catalog_content.lower())
        
        # Size indicators
        size_words = ['large', 'small', 'medium', 'jumbo', 'mini', 'compact', 'oversized']
        features['size_indicators'] = sum(1 for word in size_words if word in catalog_content.lower())
        
        # Special characters and formatting
        features['exclamation_count'] = catalog_content.count('!')
        features['question_count'] = catalog_content.count('?')
        features['caps_ratio'] = sum(1 for c in catalog_content if c.isupper()) / len(catalog_content) if catalog_content else 0
        
        return features
    
    def extract_value_features(self, catalog_content: str) -> Dict[str, float]:
        """Extract value-related features from catalog content"""
        if not isinstance(catalog_content, str):
            return {'value': 0, 'unit_multiplier': 1, 'has_unit': 0}
            
        # Parse value and unit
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
        
        return {
            'value': value,
            'unit_multiplier': unit_multiplier,
            'computed_value': computed_value,
            'has_unit': 1 if unit else 0,
            'is_dozen': 1 if 'dozen' in unit else 0,
            'is_gross': 1 if 'gross' in unit else 0,
            'is_weight': 1 if any(w in unit for w in ['lb', 'pound', 'kg', 'kilogram', 'oz', 'ounce']) else 0,
            'is_volume': 1 if any(w in unit for w in ['gallon', 'liter', 'quart', 'pint', 'ml']) else 0,
        }
    
    def create_price_bins(self, prices: np.ndarray, n_bins: int = 10) -> np.ndarray:
        """Create price bins for categorical features"""
        # Use quantile-based binning to handle outliers
        bin_edges = np.quantile(prices, np.linspace(0, 1, n_bins + 1))
        bin_edges[0] = -np.inf  # Include minimum
        bin_edges[-1] = np.inf  # Include maximum
        
        return np.digitize(prices, bin_edges) - 1
    
    def fit_transform(self, df: pd.DataFrame, text_embeddings: np.ndarray = None) -> np.ndarray:
        """Fit and transform features"""
        print("Creating advanced features...")
        
        # Extract text features
        text_features = []
        for content in df['catalog_content']:
            features = self.extract_text_features(content)
            text_features.append(features)
        
        text_df = pd.DataFrame(text_features)
        
        # Extract value features
        value_features = []
        for content in df['catalog_content']:
            features = self.extract_value_features(content)
            value_features.append(features)
        
        value_df = pd.DataFrame(value_features)
        
        # Combine all features
        feature_dfs = [text_df, value_df]
        
        if text_embeddings is not None:
            # Add text embeddings
            text_emb_df = pd.DataFrame(text_embeddings, columns=[f'text_emb_{i}' for i in range(text_embeddings.shape[1])])
            feature_dfs.append(text_emb_df)
        
        # Concatenate all features
        all_features = pd.concat(feature_dfs, axis=1)
        
        # Handle missing values
        all_features = all_features.fillna(0)
        
        # Store feature names
        self.feature_names = list(all_features.columns)
        
        # Scale features using RobustScaler (better for outliers)
        self.scaler = RobustScaler()
        scaled_features = self.scaler.fit_transform(all_features)
        
        print(f"Created {scaled_features.shape[1]} advanced features")
        return scaled_features
    
    def transform(self, df: pd.DataFrame, text_embeddings: np.ndarray = None) -> np.ndarray:
        """Transform new data using fitted scaler"""
        # Extract text features
        text_features = []
        for content in df['catalog_content']:
            features = self.extract_text_features(content)
            text_features.append(features)
        
        text_df = pd.DataFrame(text_features)
        
        # Extract value features
        value_features = []
        for content in df['catalog_content']:
            features = self.extract_value_features(content)
            value_features.append(features)
        
        value_df = pd.DataFrame(value_features)
        
        # Combine all features
        feature_dfs = [text_df, value_df]
        
        if text_embeddings is not None:
            # Add text embeddings
            text_emb_df = pd.DataFrame(text_embeddings, columns=[f'text_emb_{i}' for i in range(text_embeddings.shape[1])])
            feature_dfs.append(text_emb_df)
        
        # Concatenate all features
        all_features = pd.concat(feature_dfs, axis=1)
        
        # Handle missing values
        all_features = all_features.fillna(0)
        
        # Ensure same columns as training
        for col in self.feature_names:
            if col not in all_features.columns:
                all_features[col] = 0
        
        all_features = all_features[self.feature_names]
        
        # Scale features
        scaled_features = self.scaler.transform(all_features)
        
        return scaled_features
    
    def save(self, path: str):
        """Save the feature engineer"""
        joblib.dump({
            'scaler': self.scaler,
            'feature_names': self.feature_names,
        }, path)
    
    def load(self, path: str):
        """Load the feature engineer"""
        data = joblib.load(path)
        self.scaler = data['scaler']
        self.feature_names = data['feature_names']
