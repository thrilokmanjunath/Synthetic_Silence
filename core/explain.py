import numpy as np
import torch
from typing import List, Dict, Any, Tuple
import sys
import os

# Add workspace and subdirs to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engines.knowledge_void.void_detector import GapDetector

class GapExplainer:
    """
    Generates explainability reports for identified knowledge gaps.
    1. Keyword perturbation importance (LIME-like)
    2. SAE activation mapping (identifying missing concepts)
    """

    def __init__(self, detector: GapDetector):
        self.detector = detector

    def explain_keywords(self, keywords: List[str], similarity_threshold: float = 0.5) -> Dict[str, float]:
        """
        Computes LIME-like local feature importance by perturbing (excluding) each keyword
        and measuring the delta in the Gap Score.
        """
        if len(keywords) <= 1:
            return {k: 0.0 for k in keywords}
            
        # Get baseline score
        # Since doc_topic_dist requires a matrix, we mock a single row for the test
        mock_dist = np.array([[1.0]])
        baseline_res = self.detector.detect_gaps([keywords], mock_dist)[0]
        baseline_score = baseline_res["gap_score"]
        
        importance = {}
        for kw in keywords:
            # Create perturbed keyword set (exclude kw)
            perturbed_keywords = [k for k in keywords if k != kw]
            
            # Compute score for perturbed set
            perturbed_res = self.detector.detect_gaps([perturbed_keywords], mock_dist)[0]
            perturbed_score = perturbed_res["gap_score"]
            
            # Change in score (higher drop means the keyword was highly important for gap detection)
            delta = baseline_score - perturbed_score
            importance[kw] = float(delta)
            
        return importance

    def explain_sae_features(self, keywords: List[str], top_n: int = 3) -> List[Dict[str, Any]]:
        """
        Identify active autoencoder features and their reconstructed contribution.
        """
        if not self.detector.sae:
            return []
            
        topic_str = " ".join(keywords)
        topic_emb = self.detector.comparator.get_embeddings([topic_str], "all-MiniLM-L6-v2")[0]
        
        self.detector.sae.eval()
        with torch.no_grad():
            t_tensor = torch.tensor(topic_emb, dtype=torch.float32).unsqueeze(0)
            a, _ = self.detector.sae(t_tensor)
            
        # Extract top active feature indices
        activations = a.squeeze().numpy()
        top_indices = activations.argsort()[::-1][:top_n]
        
        explanations = []
        for idx in top_indices:
            act_val = float(activations[idx])
            if act_val > 0:
                explanations.append({
                    "feature_index": int(idx),
                    "activation_value": act_val,
                    "description": f"SAE Topic Dimension {idx} (representing abstract conceptual space)"
                })
                
        return explanations

if __name__ == "__main__":
    # Test explainer
    det = GapDetector()
    explainer = GapExplainer(det)
    
    # Run the test against a sample gap
    sample_keywords = ["topological", "homology", "persistence"]
    
    print("--- COMPUTING KEYWORD PERTURBATION IMPORTANCES ---")
    importances = explainer.explain_keywords(sample_keywords)
    for kw, imp in importances.items():
        print(f"Keyword '{kw}': impact on gap score = {imp:.6f}")
