from typing import Tuple, Optional
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class FeatureBuilder:
	def __init__(self, pca_text: int = 128, pca_image: int = 256):
		self.text_pca = PCA(n_components=pca_text, random_state=42)
		self.image_pca: Optional[PCA] = PCA(n_components=pca_image, random_state=42) if pca_image else None
		self.scaler = StandardScaler()
		self.fitted = False

	def fit(self, text_embeddings: np.ndarray, image_embeddings: Optional[np.ndarray], values: np.ndarray) -> 'FeatureBuilder':
		text_red = self.text_pca.fit_transform(text_embeddings)
		parts = [text_red]
		if self.image_pca is not None and image_embeddings is not None:
			img_red = self.image_pca.fit_transform(image_embeddings)
			parts.append(img_red)
		values = values.reshape(-1, 1)
		parts.append(values)
		X = np.hstack(parts)
		self.scaler.fit(X)
		self.fitted = True
		return self

	def transform(self, text_embeddings: np.ndarray, image_embeddings: Optional[np.ndarray], values: np.ndarray) -> np.ndarray:
		text_red = self.text_pca.transform(text_embeddings)
		parts = [text_red]
		if self.image_pca is not None and image_embeddings is not None:
			img_red = self.image_pca.transform(image_embeddings)
			parts.append(img_red)
		values = values.reshape(-1, 1)
		parts.append(values)
		X = np.hstack(parts)
		return self.scaler.transform(X)
