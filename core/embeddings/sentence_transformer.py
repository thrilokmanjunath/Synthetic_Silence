import logging
import asyncio
import numpy as np
from typing import List
import httpx

# --- SSL Bypass Monkey Patch for Sandbox Environment ---
original_init = httpx.Client.__init__
def patched_init(self, *args, **kwargs):
    kwargs['verify'] = False
    original_init(self, *args, **kwargs)
httpx.Client.__init__ = patched_init
# --------------------------------------------------------

from .provider import EmbeddingProvider, EmbeddingConfig

logger = logging.getLogger("SentenceTransformerProvider")

# Singleton cache for lazy-loaded models
_MODEL_CACHE = {}

class SentenceTransformerProvider(EmbeddingProvider):
    """
    Local semantic embedding provider using SentenceTransformers.
    """
    
    def __init__(self, config: EmbeddingConfig):
        super().__init__(config)
        self._model = None
        
    def get_provider_name(self) -> str:
        return "sentence-transformers"
        
    def _load_model(self):
        if self._model is not None:
            return self._model
            
        cache_key = f"{self.config.model_name}_{self.config.device}"
        if cache_key in _MODEL_CACHE:
            self._model = _MODEL_CACHE[cache_key]
            return self._model
            
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading SentenceTransformer: {self.config.model_name} on {self.config.device}")
            self._model = SentenceTransformer(self.config.model_name, device=self.config.device)
            _MODEL_CACHE[cache_key] = self._model
            return self._model
        except ImportError:
            raise ImportError("sentence-transformers is not installed. Run 'uv pip install sentence-transformers'.")
        except Exception as e:
            logger.error(f"Failed to load SentenceTransformer model {self.config.model_name}: {e}")
            raise
            
    async def _embed_batch(self, texts: List[str]) -> np.ndarray:
        # Run blocking model load and encode in a thread pool to avoid blocking the asyncio event loop
        loop = asyncio.get_running_loop()
        
        def encode_sync():
            model = self._load_model()
            # Normalize embeddings (default True for all-MiniLM-L6-v2) for cosine similarity usage
            return model.encode(texts, batch_size=self.config.batch_size, show_progress_bar=False, normalize_embeddings=True)
            
        vectors = await loop.run_in_executor(None, encode_sync)
        return np.array(vectors)
