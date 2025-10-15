import os
import argparse
import json
from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm
from joblib import dump
import torch

from quantity_parser import compute_scalar_value
from embed_text import TextEmbedder
from embed_image import ImageEmbedder
from preprocess import FeatureBuilder
from models import cv_models, train_best


def build_texts(df: pd.DataFrame) -> np.ndarray:
	texts = []
	for s in df['catalog_content'].astype(str).tolist():
		# Concatenate item name + bullet points + description as provided
		texts.append(s)
	text_embedder = TextEmbedder()
	return text_embedder.encode(texts)


def build_images(df: pd.DataFrame, backbone: str, image_size: int, batch: int) -> np.ndarray:
	img_embedder = ImageEmbedder(backbone_name=backbone, image_size=image_size)
	urls = df['image_link'].astype(str).tolist()
	return img_embedder.encode(urls, batch_size=batch)


def build_values(df: pd.DataFrame) -> np.ndarray:
	vals = df['catalog_content'].apply(compute_scalar_value).astype(float).to_numpy()
	return vals


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('--data_dir', type=str, required=True, help='Path to dataset folder with train.csv and test.csv')
	parser.add_argument('--out', type=str, default='test_out.csv')
	parser.add_argument('--pca_text', type=int, default=128)
	parser.add_argument('--pca_image', type=int, default=256)
	parser.add_argument('--checkpoint_dir', type=str, default=str(Path(__file__).resolve().parents[1] / 'artifacts' / 'checkpoints'))
	parser.add_argument('--precompute_text_only', action='store_true', help='Only compute and cache text embeddings for train and test, then exit')
	parser.add_argument('--text_value_only', action='store_true', help='Skip image embeddings; use only text embeddings and scalar value')
	parser.add_argument('--image_backbone', type=str, default='resnet18', help='Image backbone: resnet18|resnet34|resnet50')
	parser.add_argument('--image_size', type=int, default=224)
	parser.add_argument('--img_batch', type=int, default=128)
	parser.add_argument('--cv_splits', type=int, default=5)
	parser.add_argument('--force_model', type=str, default='', help="Force model: one of ['RandomForest','MLP','GBR','HGB']")
	args = parser.parse_args()

	train_path = os.path.join(args.data_dir, 'train.csv')
	test_path = os.path.join(args.data_dir, 'test.csv')
	train = pd.read_csv(train_path)
	test = pd.read_csv(test_path)

	device = 'cuda' if torch.cuda.is_available() else 'cpu'
	if device == 'cuda':
		gpu_name = torch.cuda.get_device_name(0)
		print(f"GPU detected: {gpu_name}")
	else:
		print('GPU not detected, running on CPU')

	print('Embedding text...')
	train_text = build_texts(train)
	test_text = build_texts(test)

	if args.precompute_text_only:
		print('Text embeddings computed and cached. Exiting as --precompute_text_only is set.')
		print('Train text shape:', train_text.shape, 'Test text shape:', test_text.shape)
		return

	if not args.text_value_only:
		print('Embedding images...')
		train_img = build_images(train, args.image_backbone, args.image_size, args.img_batch)
		test_img = build_images(test, args.image_backbone, args.image_size, args.img_batch)
	else:
		train_img = None
		test_img = None

	print('Parsing scalar values...')
	train_val = build_values(train)
	test_val = build_values(test)

	fb = FeatureBuilder(pca_text=args.pca_text, pca_image=(0 if args.text_value_only else args.pca_image))
	fb.fit(train_text, train_img, train_val)
	X_train = fb.transform(train_text, train_img, train_val)
	X_test = fb.transform(test_text, test_img, test_val)
	y = train['price'].astype(float).to_numpy()

	print('Cross-validating models...')
	best_name, results = cv_models(X_train, y, cv_splits=args.cv_splits)
	if args.force_model:
		force = args.force_model.strip()
		if force in {'RandomForest','MLP','GBR','HGB'}:
			best_name = force
		else:
			print(f"Warning: Unknown force_model '{force}', ignoring.")
	print('CV SMAPE:', results)
	print('Best model:', best_name)

	model = train_best(X_train, y, best_name)
	pred = model.predict(X_test)
	pred = np.maximum(pred, 0.01)

	ckpt_dir = Path(args.checkpoint_dir)
	ckpt_dir.mkdir(parents=True, exist_ok=True)
	timestamp = datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')
	dump(fb, ckpt_dir / f'feature_builder_{timestamp}.joblib')
	dump(model, ckpt_dir / f'model_{best_name}_{timestamp}.joblib')
	with open(ckpt_dir / f'metadata_{timestamp}.json', 'w', encoding='utf-8') as f:
		json.dump({
			'cv_smape': results,
			'best_model': best_name,
			'pca_text': args.pca_text,
			'pca_image': args.pca_image,
			'num_train': int(len(train)),
			'num_test': int(len(test))
		}, f, indent=2)

	out_df = test[['sample_id']].copy()
	out_df['price'] = pred.astype(float)
	out_path = os.path.join(args.data_dir, args.out) if not os.path.isabs(args.out) else args.out
	out_df.to_csv(out_path, index=False)
	print('Saved predictions to', out_path)
	print('Checkpoints saved to', str(ckpt_dir))


if __name__ == '__main__':
	main()
