import torch
import torch.nn.functional as F
from typing import List, Dict, Any, Tuple
from src.models.silence_sae import SilenceSAE
import logging
from datetime import datetime, UTC

logger = logging.getLogger("TopicSAEEngine")

class TopicSAEEngine:
    """
    Executable TopicSAE Engine wrapping the core mathematical models.
    Supports real-time fitting on evidence manifolds, feature extraction, 
    and graph projection constraints.
    """
    def __init__(self, input_dim: int = 384, feature_dim: int = 2048, top_k: int = 32):
        self.input_dim = input_dim
        self.model = SilenceSAE(input_dim=input_dim, feature_dim=feature_dim, top_k=top_k)
        
    async def fit(self, embeddings: torch.Tensor, epochs: int = 50, lr: float = 1e-3) -> float:
        """Trains the SAE on the provided dense evidence manifold."""
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.model.train()
        
        final_loss = 0.0
        for _ in range(epochs):
            optimizer.zero_grad()
            loss, metrics = self.model.compute_loss(embeddings)
            loss.backward()
            optimizer.step()
            final_loss = loss.item()
            
        logger.info(f"TopicSAEEngine fit complete. Recon Loss: {metrics['sae/recon_loss']:.4f}")
        return final_loss

    async def analyze(self, claim_embedding: torch.Tensor) -> Dict[str, Any]:
        """
        Analyzes a single claim against the fitted SAE to extract active topics, 
        sparsity, and reconstruction anomalies (Information Voids).
        """
        self.model.eval()
        with torch.no_grad():
            a, z_recon, _ = self.model(claim_embedding.unsqueeze(0))
            mse = F.mse_loss(z_recon, claim_embedding.unsqueeze(0)).item()
            
            # Extract active features
            active_indices = torch.nonzero(a.squeeze(0)).squeeze(-1).tolist()
            active_values = a.squeeze(0)[active_indices].tolist()
            
        return {
            "reconstruction_error": mse,
            "active_features": list(zip(active_indices, active_values)),
            "sparsity_score": self.model.get_silence_score_from_activations(a).item(),
            "timestamp": datetime.now(UTC).isoformat()
        }

    async def project_to_graph(self, claim_id: str, analysis_result: Dict[str, Any], session, run_id: str) -> None:
        """
        Controlled projection layer. Proposes graph mutations based on SAE output.
        Must not silently overwrite nodes. Validates thresholds before creating a Void.
        """
        logger.info(f"TopicSAE proposing graph mutation for MSE {analysis_result['reconstruction_error']}")
        
        # 1. Validation constraints
        mse = analysis_result["reconstruction_error"]
        sparsity = analysis_result["sparsity_score"]
        
        if mse < 0.05:
            logger.info("Claim is strongly supported by evidence manifold. No Void detected.")
            return
            
        # 2. Graph Mutation Proposal
        from database.models import KnowledgeVoid
        import uuid
        
        void_desc = (
            f"Topological Void Detected [Run: {run_id}]\n"
            f"MSE: {mse:.4f} | Sparsity: {sparsity:.4f}\n"
            f"Active Features: {len(analysis_result['active_features'])}"
        )
        
        void = KnowledgeVoid(
            id=str(uuid.uuid4()),
            claim_id=claim_id,
            void_description=void_desc,
            sae_reconstruction_error=mse,
            isolation_score=1.0 # High MSE implies isolation
        )
        
        session.add(void)
        session.commit()
        logger.info(f"KnowledgeVoid {void.id} committed to graph.")
