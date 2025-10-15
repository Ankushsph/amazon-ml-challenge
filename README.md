# Amazon ML Challenge - Smart Product Pricing

Pipeline overview:
- Text embeddings: Sentence-Transformer
- Image embeddings: ResNet50
- Quantity normalization: parse Value/Unit from text
- Regressors: RandomForest and MLP (CV with SMAPE)

Usage
1) pip install -r requirements.txt
2) python src\run.py --data_dir "C:\\Users\\Srijit\\Downloads\\student_resource\\student_resource\\dataset" --out test_out.csv

Artifacts and caches are stored under artifacts/.
