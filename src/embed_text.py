from typing import List
import os
import hashlib
import numpy as np
import torch
from joblib import dump, load

# Put model caches on the project drive to avoid filling system drive
_ART_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'artifacts')
os.makedirs(_ART_DIR, exist_ok=True)
os.environ.setdefault('HF_HOME', os.path.join(_ART_DIR, 'hf_cache'))
os.environ.setdefault('TRANSFORMERS_CACHE', os.path.join(_ART_DIR, 'hf_cache'))
os.environ.setdefault('SENTENCE_TRANSFORMERS_HOME', os.path.join(_ART_DIR, 'hf_cache'))
os.environ.setdefault('TRANSFORMERS_NO_TF', '1')
os.environ.setdefault('USE_TF', '0')

from sentence_transformers import SentenceTransformer

_CACHE_FILE = os.path.join(_ART_DIR, 'text_emb_cache.joblib')
os.makedirs(os.path.dirname(_CACHE_FILE), exist_ok=True)



class TextEmbedder:
	def __init__(self, model_name: str = 'sentence-transformers/paraphrase-MiniLM-L3-v2'):
		self.model_name = model_name
		self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
		self.model = SentenceTransformer(model_name, device=self.device)
		# Cap sequence length to keep throughput high
		try:
			self.model.max_seq_length = 256
		except Exception:
			pass
		# Prefer FP16 on GPU for speed
		if self.device == 'cuda':
			try:
				self.model = self.model.to(torch.float16)
			except Exception:
				pass
		self.cache = {}
		if os.path.exists(_CACHE_FILE):
			try:
				self.cache = load(_CACHE_FILE)
			except Exception:
				self.cache = {}

	def _key(self, text: str) -> str:
		m = hashlib.sha256()
		m.update(self.model_name.encode('utf-8'))
		m.update((text or '').encode('utf-8'))
		return m.hexdigest()

	def encode(self, texts: List[str]) -> np.ndarray:
		keys = [self._key(t if isinstance(t, str) else '') for t in texts]
		embeddings = []
		missing_idx = []
		missing_texts = []
		for i, k in enumerate(keys):
			if k in self.cache:
				embeddings.append(self.cache[k])
			else:
				embeddings.append(None)
				missing_idx.append(i)
				missing_texts.append(texts[i] if isinstance(texts[i], str) else '')
		if missing_texts:
			# Larger batch on GPU for speed
			batch_size = 128 if self.device == 'cuda' else 16
			new_embs = self.model.encode(
				missing_texts,
				batch_size=batch_size,
				normalize_embeddings=True,
				show_progress_bar=True,
			)
			for idx, k, emb in zip(missing_idx, [keys[i] for i in missing_idx], new_embs):
				self.cache[k] = np.asarray(emb, dtype=float)
				embeddings[idx] = self.cache[k]
		try:
			dump(self.cache, _CACHE_FILE)
		except Exception:
			# Best-effort cache persistence
			pass
		return np.vstack([np.asarray(e, dtype=float) for e in embeddings])
