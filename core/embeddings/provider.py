import logging
from abc import ABC, abstractmethod
from typing import List, Optional, Union
from pydantic import BaseModel
import numpy as np

logger = logging.getLogger("EmbeddingProvider")

class EmbeddingConfig(BaseModel):
    model_name: str
    dimension: int
    device: str = "cpu"
    batch_size: int = 32

class EmbeddingResult(BaseModel):
    vectors: np.ndarray
    dimension: int
    model_name: str
    provider: str
    
    model_config = {"arbitrary_types_allowed": True}

class EmbeddingFailure(Exception):
    def __init__(self, message: str, provider: str, error_type: str = "general"):
        super().__init__(message)
        self.provider = provider
        self.error_type = error_type

class EmbeddingProvider(ABC):
    """
    Abstract base class for Semantic Embedding providers.
    Ensures safe, validated embeddings for scientific down-stream inference.
    """
    
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        
    @abstractmethod
    def get_provider_name(self) -> str:
        pass
        
    @abstractmethod
    async def _embed_batch(self, texts: List[str]) -> np.ndarray:
        """Internal subclass implementation."""
        pass
        
    async def embed(self, text: str) -> EmbeddingResult:
        """Encode a single text."""
        return await self.embed_batch([text])
        
    async def embed_batch(self, texts: List[str]) -> EmbeddingResult:
        """
        Encode a batch of texts and rigorously validate the output tensors.
        """
        if not texts:
            raise EmbeddingFailure("Empty input provided for embedding.", self.get_provider_name(), "empty_input")
            
        try:
            vectors = await self._embed_batch(texts)
        except Exception as e:
            logger.error(f"Embedding failed: {str(e)}")
            raise EmbeddingFailure(f"Provider failed to embed: {str(e)}", self.get_provider_name(), "provider_error")
            
        # Validation checks
        if not isinstance(vectors, np.ndarray):
            vectors = np.array(vectors)
            
        if vectors.shape[0] != len(texts):
            raise EmbeddingFailure(
                f"Batch size mismatch. Expected {len(texts)}, got {vectors.shape[0]}", 
                self.get_provider_name(), 
                "shape_mismatch"
            )
            
        if vectors.shape[1] != self.config.dimension:
            raise EmbeddingFailure(
                f"Dimension mismatch. Expected {self.config.dimension}, got {vectors.shape[1]}", 
                self.get_provider_name(), 
                "dimension_mismatch"
            )
            
        if not np.isfinite(vectors).all():
            raise EmbeddingFailure(
                "NaN or Inf detected in embedding vectors.", 
                self.get_provider_name(), 
                "invalid_values"
            )
            
        return EmbeddingResult(
            vectors=vectors,
            dimension=self.config.dimension,
            model_name=self.config.model_name,
            provider=self.get_provider_name()
        )
