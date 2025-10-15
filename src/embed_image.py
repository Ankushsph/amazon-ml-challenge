import os
import io
import hashlib
import numpy as np
import requests
from PIL import Image
import torch
from torchvision import models, transforms
from joblib import dump, load
from tqdm import tqdm

_ART_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'artifacts')
_IMG_DIR = os.path.join(_ART_DIR, 'images')
_CACHE_FILE = os.path.join(_ART_DIR, 'image_emb_cache.joblib')

os.makedirs(_IMG_DIR, exist_ok=True)




class ImageEmbedder:
	def __init__(self, backbone_name: str = 'resnet18', image_size: int = 224):
		self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
		self.backbone_name = backbone_name
		self.image_size = int(image_size)
		# Choose a fast backbone by default; upgradable via args
		if backbone_name == 'resnet50':
			backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
		elif backbone_name == 'resnet34':
			backbone = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
		else:
			backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
		self.out_dim = int(backbone.fc.in_features)
		self.model = torch.nn.Sequential(*(list(backbone.children())[:-1]))
		self.model.eval().to(self.device)
		if self.device.type == 'cuda':
			try:
				self.model = self.model.half()
			except Exception:
				pass
		self.preprocess = transforms.Compose([
			transforms.Resize(self.image_size + 32),
			transforms.CenterCrop(self.image_size),
			transforms.ToTensor(),
			transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
		])
		self.cache = {}
		if os.path.exists(_CACHE_FILE):
			try:
				self.cache = load(_CACHE_FILE)
			except Exception:
				self.cache = {}

	def _key(self, url: str) -> str:
		m = hashlib.sha256()
		# Use only URL hash to match existing cache
		m.update(url.encode('utf-8'))
		return m.hexdigest()

	def _download(self, url: str) -> str:
		if not isinstance(url, str) or not url:
			return ''
		fname = os.path.join(_IMG_DIR, os.path.basename(url.split('?')[0]))
		if not os.path.exists(fname):
			try:
				r = requests.get(url, timeout=15)
				r.raise_for_status()
				with open(fname, 'wb') as f:
					f.write(r.content)
			except Exception:
				return ''
		return fname if os.path.exists(fname) else ''

	def encode(self, urls, batch_size: int = 128):
		keys = [self._key(u if isinstance(u, str) else '') for u in urls]
		embs = []
		for k in keys:
			vec = self.cache.get(k)
			if isinstance(vec, np.ndarray):
				embs.append(vec)
			else:
				embs.append(None)
		indices_to_compute = [i for i, e in enumerate(embs) if e is None]
		for start in tqdm(range(0, len(indices_to_compute), batch_size), desc='Image embedding', unit='batch'):
			chunk_idx = indices_to_compute[start:start+batch_size]
			batch_imgs = []
			for i in chunk_idx:
				path = self._download(urls[i])
				img = None
				try:
					if path:
						img = Image.open(path).convert('RGB')
				except Exception:
					img = None
				if img is None:
					img = Image.new('RGB', (224, 224), color=(255, 255, 255))
				batch_imgs.append(self.preprocess(img))
			if not batch_imgs:
				continue
			with torch.no_grad():
				batch_tensor = torch.stack(batch_imgs)
				if self.device.type == 'cuda':
					batch_tensor = batch_tensor.half()
				batch_tensor = batch_tensor.to(self.device)
				feat = self.model(batch_tensor).squeeze(-1).squeeze(-1).float().cpu().numpy()
				feat = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-8)
				for i, vec in zip(chunk_idx, feat):
					self.cache[keys[i]] = vec.astype(float)
					embs[i] = self.cache[keys[i]]
		try:
			dump(self.cache, _CACHE_FILE)
		except Exception:
			pass
		# Ensure consistent dimensionality even if some legacy cached vectors slip in
		aligned = []
		for e in embs:
			v = np.asarray(e, dtype=float)
			if v.shape[0] != self.out_dim:
				if v.shape[0] > self.out_dim:
					v = v[:self.out_dim]
				else:
					pad = np.zeros(self.out_dim - v.shape[0], dtype=float)
					v = np.concatenate([v, pad], axis=0)
			aligned.append(v)
		return np.vstack(aligned)
