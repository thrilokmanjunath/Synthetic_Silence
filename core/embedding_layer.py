import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
import sys
import os

# Add workspace to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class EmbeddingComparator:
    """
    Compares embedding quality across models (MiniLM, BGE, SciBERT)
    and computes clustering evaluation metrics.
    """
    
    def __init__(self):
        # We define backbones. In production, we'd load SentenceTransformer(model_name).
        # We provide a mock capability for offline safety and rapid testing.
        self.mock_mode = False
        
    def get_embeddings(self, texts: List[str], model_name: str) -> np.ndarray:
        """
        Encode text using sentence transformers. Falls back to mock embeddings
        if offline or model loading fails.
        """
        if self.mock_mode or not texts:
            # Generate deterministic mock embeddings based on text length and content hashes
            # For 768 dimensions (or model-specific dims)
            dim = 768 if "large" in model_name or "scibert" in model_name else 384
            np.random.seed(42)
            embeddings = []
            for t in texts:
                # Deterministic random vector derived from text content
                h = hash(t) % (2**32)
                np.random.seed(h)
                embeddings.append(np.random.randn(dim))
            return np.array(embeddings)

        try:
            from sentence_transformers import SentenceTransformer
            print(f"Loading embedding model: {model_name}...")
            model = SentenceTransformer(model_name)
            embeddings = model.encode(texts, show_progress_bar=False)
            return np.array(embeddings)
        except Exception as e:
            print(f"Warning: Failed to load '{model_name}' ({e}). Falling back to deterministic mock embeddings.")
            # Set mock mode for this run
            self.mock_mode = True
            return self.get_embeddings(texts, model_name)

    def evaluate_embeddings(self, embeddings: np.ndarray, num_clusters: int = 3) -> Dict[str, float]:
        """
        Evaluate embedding structure using K-Means clustering.
        Computes Silhouette, Davies-Bouldin, and Calinski-Harabasz metrics.
        """
        if len(embeddings) < num_clusters + 1:
            return {
                "silhouette": 0.0,
                "davies_bouldin": 0.0,
                "calinski_harabasz": 0.0
            }
            
        # Fit K-Means
        kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)
        
        # Calculate metrics
        sil = float(silhouette_score(embeddings, labels))
        db = float(davies_bouldin_score(embeddings, labels))
        ch = float(calinski_harabasz_score(embeddings, labels))
        
        return {
            "silhouette": sil,
            "davies_bouldin": db,
            "calinski_harabasz": ch
        }

    def reduce_dimensions(self, embeddings: np.ndarray, method: str = "pca", n_components: int = 2) -> np.ndarray:
        """
        Reduce dimensions for visualization. Supported: 'pca', 'tsne', 'umap'.
        """
        if len(embeddings) < n_components:
            return np.zeros((len(embeddings), n_components))
            
        if method.lower() == "pca":
            pca = PCA(n_components=n_components, random_state=42)
            return pca.fit_transform(embeddings)
            
        elif method.lower() == "tsne":
            # Perplexity adjustment for small datasets
            perplexity = min(30, max(2, len(embeddings) - 1))
            tsne = TSNE(n_components=n_components, perplexity=perplexity, random_state=42, init='random')
            return tsne.fit_transform(embeddings)
            
        elif method.lower() == "umap":
            try:
                import umap
                reducer = umap.UMAP(n_components=n_components, random_state=42)
                return reducer.fit_transform(embeddings)
            except ImportError:
                print("umap-learn is not installed. Falling back to PCA for dimension reduction.")
                return self.reduce_dimensions(embeddings, method="pca", n_components=n_components)
                
        else:
            raise ValueError(f"Unknown dimension reduction method: {method}")

if __name__ == "__main__":
    # Test comparative suite
    test_texts = [
        "Large Language Models are neural networks trained on massive text corpora.",
        "Generative Adversarial Networks employ a generator and a discriminator in zero-sum game.",
        "Transformers utilize self-attention mechanisms to model sequence representations.",
        "Reinforcement Learning from Human Feedback aligns language models with human preferences.",
        "Retrieval Augmented Generation queries external databases to ground model responses."
    ]
    
    comparator = EmbeddingComparator()
    comparator.mock_mode = True # Set mock mode to bypass network requests
    
    for model in ["all-MiniLM-L6-v2", "BAAI/bge-large-en-v1.5", "allenai/scibert_scivocab_uncased"]:
        embs = comparator.get_embeddings(test_texts, model)
        metrics = comparator.evaluate_embeddings(embs, num_clusters=2)
        reduced = comparator.reduce_dimensions(embs, method="pca", n_components=2)
        
        print(f"\nModel: {model}")
        print(f"Embedding shape: {embs.shape}")
        print(f"Evaluation: {metrics}")
        print(f"PCA Reduced shape: {reduced.shape}")
