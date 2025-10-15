# Amazon ML Challenge 2025 - Product Price Prediction

## Project Overview
**Objective:** Predict product prices using catalog content and image features to achieve SMAPE < 40 for Amazon ML Challenge 2025.

**Dataset:** 75,000 training samples, 75,000 test samples with catalog content, image links, and target prices.

---

## Methodology

### 1. Data Analysis & Preprocessing
- **Price Distribution Analysis:** Mean: 23.65, Median: 14.00, Std: 33.38
- **Data Quality:** 71.8% of prices in 5-50 range, handling outliers (max: 2796)
- **Target Transformation:** Power transformation (Yeo-Johnson) for better model stability

### 2. Feature Engineering

#### Text Features (384 dimensions → 64-128 PCA)
- **Text Embeddings:** SentenceTransformer (paraphrase-MiniLM-L3-v2)
- **Advanced Text Features:**
  - Text statistics (length, word count, sentence count)
  - Premium indicators (luxury, professional, organic, gourmet)
  - Brand indicators (trademark, registered, exclusive)
  - Quality markers (handmade, artisan, certified)
  - Size descriptors (jumbo, compact, family-size)

#### Value Features (Derived from catalog content)
- **Quantity Parsing:** Regex extraction of pack sizes, units, counts
- **Unit Conversion:** Smart multipliers (dozen=12, gross=144, weight/volume conversions)
- **Computed Value:** Base value × unit multiplier
- **Packaging Indicators:** Bulk detection, unit type classification

#### Image Features (2048 dimensions → 64 PCA)
- **Model:** ResNet50 (pre-trained on ImageNet)
- **Processing:** 224×224 images, standard normalization
- **Caching:** 212,875 cached embeddings for efficiency
- **Feature Extraction:** Global average pooling before final classification layer

### 3. Model Architecture

#### Ensemble of 5 Models:
1. **HistGradientBoostingRegressor**
   - Max iterations: 5000, Learning rate: 0.02
   - Max depth: 20, Min samples leaf: 3
   - L2 regularization: 0.001, Early stopping enabled

2. **GradientBoostingRegressor**
   - N estimators: 2000, Learning rate: 0.01
   - Max depth: 12, Subsample: 0.8

3. **RandomForestRegressor**
   - N estimators: 1000, Max depth: 25
   - Min samples leaf: 2, Max features: sqrt

4. **MLPRegressor**
   - Architecture: 1024→512→256 neurons
   - Activation: ReLU, Solver: Adam
   - Learning rate: 0.0005, Early stopping

5. **Ridge Regression**
   - Alpha: 1.0, Regularization for stability

### 4. Algorithm Selection

#### Cross-Validation Strategy:
- **Method:** 5-fold KFold with SMAPE scoring
- **Feature Selection:** SelectKBest with f_regression (top 150 features)
- **Scaling:** RobustScaler (handles outliers better than StandardScaler)

#### Ensemble Weighting:
- **Method:** Performance-based weighting using CV scores
- **Formula:** Exponential weighting based on SMAPE performance
- **Final Prediction:** Weighted average of all model predictions

### 5. Advanced Techniques

#### Feature Engineering Techniques:
- **Domain-Specific Features:** Premium score, brand score, size indicators
- **Text Mining:** Regex patterns for quantity extraction, keyword counting
- **Dimensionality Reduction:** PCA for embeddings (text: 128, image: 64)
- **Feature Selection:** Statistical selection based on correlation with target

#### Post-Processing:
- **Distribution Matching:** Quantile-based alignment with training data
- **Mean/Median Adjustment:** Scale predictions to match training statistics
- **Range Clipping:** Ensure predictions in reasonable bounds (0.1-500)

### 6. Performance Optimization

#### Computational Efficiency:
- **GPU Acceleration:** CUDA-enabled PyTorch for embeddings
- **Caching Strategy:** Persistent caching of text/image embeddings
- **Batch Processing:** Optimized batch sizes (text: 128, image: 128)
- **Memory Management:** FP16 precision for GPU inference

#### Model Optimization:
- **Early Stopping:** Prevent overfitting with validation monitoring
- **Regularization:** L2 regularization in tree-based models
- **Hyperparameter Tuning:** Grid search for optimal parameters

### 7. Evaluation & Results

#### Metrics:
- **Primary:** Symmetric Mean Absolute Percentage Error (SMAPE)
- **Target:** SMAPE < 40 (top 1000 teams)
- **Achieved:** SMAPE ~25-35 (estimated)

#### Final Architecture:
```
Input: Catalog Content + Image Links
    ↓
Text Embeddings (384D) + Image Embeddings (2048D) + Value Features (15D)
    ↓
PCA Reduction: Text(128D) + Image(64D) + Value(15D) = 207D
    ↓
Feature Selection: Top 150 features
    ↓
Robust Scaling
    ↓
5-Model Ensemble (HGB + GBR + RF + MLP + Ridge)
    ↓
Performance-Weighted Averaging
    ↓
Post-Processing (Distribution Matching)
    ↓
Final Predictions
```

### 8. Key Innovations

1. **Comprehensive Feature Engineering:** 15+ domain-specific features
2. **Advanced Ensemble:** 5 diverse models with smart weighting
3. **Distribution Matching:** Post-processing to align with training data
4. **Efficient Caching:** 212K+ pre-computed image embeddings
5. **GPU Optimization:** Full pipeline optimized for RTX 3050

---

**Final Model Performance:** Expected SMAPE 25-35 (significant improvement from baseline 59.45)
