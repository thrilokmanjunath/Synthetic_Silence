import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
from typing import List, Dict, Tuple, Any, Optional
from sqlalchemy.orm import sessionmaker
from sqlalchemy import create_engine, select
import sys
import os
from sklearn.ensemble import IsolationForest

# Add workspace and models directories to path, forcing search priority to resolve shadowing conflicts
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from database.models import Paper, Topic, PaperTopic, Claim, Evidence, KnowledgeVoid
from engines.knowledge_graph.graph_builder import GraphBuilder
from core.embeddings import SentenceTransformerProvider, EmbeddingConfig
import asyncio

class EmbeddingComparator:
    def __init__(self):
        self.provider = SentenceTransformerProvider(EmbeddingConfig(model_name="all-MiniLM-L6-v2", dimension=384, device="cpu"))
        self.mock_mode = False
        
    def get_embeddings(self, texts: List[str], model_name: str) -> np.ndarray:
        if not texts:
            return np.array([])
        res = asyncio.run(self.provider.embed_batch(texts))
        return res.vectors

from src.models.silence_sae import SilenceSAE

class GapDetector:
    """
    Quantifies and ranks knowledge gaps using:
    1. Local density of embeddings (KDE)
    2. Network centrality (Citation Isolation)
    3. SAE reconstruction error (Information Void detection)
    """
    
    def __init__(self, db_url: str = "sqlite:///synthetic_silence.db"):
        self.engine = create_engine(db_url)
        self.Session = sessionmaker(bind=self.engine)
        self.comparator = EmbeddingComparator()
        self.comparator.mock_mode = True # Default to offline mock for test safety
        self.graph_builder = GraphBuilder()
        self.sae = None
        self.iso_forest = None

    def train_sae(self, embeddings: np.ndarray, epochs: int = 20, lr: float = 1e-3) -> float:
        """Train the SilenceSAE on dense literature representations."""
        if len(embeddings) < 5:
            print("Not enough embeddings to train SAE. Skipping.")
            return 0.0
            
        input_dim = embeddings.shape[1]
        self.sae = SilenceSAE(input_dim=input_dim, feature_dim=input_dim * 2, top_k=min(8, input_dim))
        
        optimizer = torch.optim.Adam(self.sae.parameters(), lr=lr)
        x_tensor = torch.tensor(embeddings, dtype=torch.float32)
        
        self.sae.train()
        loss_val = 0.0
        for epoch in range(epochs):
            optimizer.zero_grad()
            loss, metrics = self.sae.compute_loss(x_tensor)
            loss.backward()
            optimizer.step()
            loss_val = loss.item()
            
        print(f"SilenceSAE trained successfully. Final reconstruction MSE: {metrics['sae/recon_loss']:.6f}")
        return loss_val

    def compute_density(self, candidate_emb: np.ndarray, paper_embs: np.ndarray, band_width: float = 1.0) -> float:
        """
        Compute local knowledge density using a simple Gaussian Kernel Density Estimation.
        Lower density indicates sparse topic regions (potential gaps).
        """
        # Distances from candidate to all paper embeddings
        dists = np.linalg.norm(paper_embs - candidate_emb, axis=1)
        # Gaussian kernel evaluation
        kernel_vals = np.exp(-0.5 * (dists / band_width) ** 2) / (band_width * np.sqrt(2 * np.pi))
        return float(np.mean(kernel_vals))

    def compute_isolation(self, paper_ids: List[str], citation_graph: nx.DiGraph) -> float:
        """
        Compute Citation Isolation Score.
        1.0 means completely isolated (zero references and zero citations).
        0.0 means highly central and integrated into the literature.
        """
        if not paper_ids or citation_graph.number_of_nodes() == 0:
            return 1.0
            
        degrees = []
        for pid in paper_ids:
            if citation_graph.has_node(pid):
                # in-degree (citations) + out-degree (references)
                deg = citation_graph.in_degree(pid) + citation_graph.out_degree(pid)
                degrees.append(deg)
            else:
                degrees.append(0)
                
        avg_degree = np.mean(degrees)
        # Normalize: degree of 10+ is fully integrated (isolation -> 0.0)
        isolation = 1.0 - min(1.0, avg_degree / 10.0)
        return float(isolation)

    def detect_gaps(self, topics: List[List[str]], doc_topic_dist: np.ndarray) -> List[Dict[str, Any]]:
        """
        Rank topics by Gap Score and Research Opportunity Score.
        """
        session = self.Session()
        papers = session.scalars(select(Paper)).all()
        
        if not papers:
            print("No papers found in database to detect gaps.")
            session.close()
            return []
            
        # Get all paper embeddings
        abstracts = [p.abstract or p.title for p in papers]
        paper_embs = self.comparator.get_embeddings(abstracts, "all-MiniLM-L6-v2")
        paper_ids = [str(p.id) for p in papers]
        
        # Train SAE
        self.train_sae(paper_embs)
        
        # Build network graph
        citation_graph = self.graph_builder.build_citation_graph(session)
        
        # Train Isolation Forest baseline
        self.iso_forest = IsolationForest(contamination='auto', random_state=42)
        if len(paper_embs) > 0:
            self.iso_forest.fit(paper_embs)
        
        results = []
        self.sae.eval()
        
        for topic_idx, topic_words in enumerate(topics):
            # Compute representative embedding for the topic using word queries
            topic_str = " ".join(topic_words)
            topic_emb = self.comparator.get_embeddings([topic_str], "all-MiniLM-L6-v2")[0]
            
            # 1. Density
            density = self.compute_density(topic_emb, paper_embs)
            
            # 2. Isolation
            # Find papers heavily associated with this topic (weight > 0.3)
            associated_pids = []
            for doc_idx, dists in enumerate(doc_topic_dist):
                if dists[topic_idx] > 0.3:
                    associated_pids.append(paper_ids[doc_idx])
            isolation = self.compute_isolation(associated_pids, citation_graph)
            
            # 3. SAE Reconstruction Error
            with torch.no_grad():
                t_emb = torch.tensor(topic_emb, dtype=torch.float32).unsqueeze(0)
                a, recon, _ = self.sae(t_emb)
                sae_error = float(F.mse_loss(recon, t_emb).item())
                
            # Compute Gap Score (0 = crowded area, 1 = major knowledge gap)
            # Normalizing density (closer to 0 is gap)
            norm_density = min(1.0, density * 5.0)
            gap_score = 0.4 * (1.0 - norm_density) + 0.3 * isolation + 0.3 * min(1.0, sae_error * 10.0)
            
            # Research Opportunity Score: highlights topics that are isolated but represent
            # under-explored intersections of keywords
            opportunity_score = gap_score * (1.0 - norm_density)
            
            # 4. Baseline Isolation Forest
            iso_score = 0.0
            if self.iso_forest is not None and len(paper_embs) > 0:
                # score_samples returns negative anomaly score (lower is more anomalous)
                # We invert it so higher = more anomalous (gap)
                iso_score = -float(self.iso_forest.score_samples(topic_emb.reshape(1, -1))[0])
            
            results.append({
                "topic_idx": topic_idx,
                "keywords": topic_words,
                "density": density,
                "isolation": isolation,
                "sae_reconstruction_error": sae_error,
                "baseline_iso_forest_anomaly": iso_score,
                "gap_score": gap_score,
                "research_opportunity_score": opportunity_score
            })
            
        session.close()
        # Sort by gap score descending
        results.sort(key=lambda x: x["gap_score"], reverse=True)
        return results

    def detect_claim_void(self, claim: Claim) -> Optional[KnowledgeVoid]:
        """
        V2 Platform Method: Analyzes evidence for a specific claim using the Top-K SAE.
        If the evidence cannot reconstruct the claim's latent embedding, it indicates a Knowledge Void.
        """
        session = self.Session()
        evidence_list = session.scalars(select(Evidence).where(Evidence.claim_id == claim.id)).all()
        
        if not evidence_list:
            # Absolute void: No evidence retrieved at all
            void = KnowledgeVoid(
                claim_id=claim.id,
                void_description=f"Complete Information Void: No external literature found discussing the concepts in claim: '{claim.text[:50]}...'",
                sae_reconstruction_error=1.0,  # Max error
                isolation_score=1.0 # Max isolation
            )
            session.add(void)
            session.commit()
            session.refresh(void)
            session.close()
            return void
            
        # 1. Embed Evidence
        evidence_snippets = [e.snippet for e in evidence_list]
        evidence_embs = self.comparator.get_embeddings(evidence_snippets, "all-MiniLM-L6-v2")
        
        # 2. Embed Claim
        claim_emb = self.comparator.get_embeddings([claim.text], "all-MiniLM-L6-v2")[0]
        
        # 3. Train SAE on Evidence (the local "Reality" manifold)
        self.train_sae(evidence_embs, epochs=30, lr=1e-2)
        
        # 4. Attempt to reconstruct Claim from the Evidence manifold
        self.sae.eval()
        with torch.no_grad():
            t_emb = torch.tensor(claim_emb, dtype=torch.float32).unsqueeze(0)
            a, recon, _ = self.sae(t_emb)
            sae_error = float(F.mse_loss(recon, t_emb).item())
            
        # 5. Density against evidence
        density = self.compute_density(claim_emb, evidence_embs)
        isolation_score = 1.0 - min(1.0, density * 5.0) # High density = low isolation
            
        # Threshold for mathematical void.
        if sae_error > 0.05 or isolation_score > 0.8:
            void = KnowledgeVoid(
                claim_id=claim.id,
                void_description=f"Topological Void Detected: The claim diverges mathematically from retrieved evidence. (MSE: {sae_error:.4f})",
                sae_reconstruction_error=sae_error,
                isolation_score=isolation_score
            )
            session.add(void)
            session.commit()
            session.refresh(void)
            session.close()
            return void
            
        session.close()
        return None

if __name__ == "__main__":
    # Smoke test gap detector
    detector = GapDetector()
    
    # Generate mock topics and doc distributions
    mock_topics = [
        ["reinforcement", "learning", "human", "feedback", "alignment"],
        ["topological", "data", "analysis", "homology", "persistence"],
        ["transformers", "self-attention", "sequence", "translation", "attention"]
    ]
    mock_dist = np.array([
        [0.8, 0.1, 0.1],
        [0.2, 0.7, 0.1],
        [0.1, 0.1, 0.8],
        [0.6, 0.2, 0.2],
        [0.1, 0.2, 0.7]
    ])
    
    # We run the detector (which will query the DB entries created by harvester in the previous test)
    gaps = detector.detect_gaps(mock_topics, mock_dist)
    print("\n--- DETECTED KNOWLEDGE GAPS ---")
    for gap in gaps:
        print(f"\nTopic keywords: {gap['keywords']}")
        print(f"  Gap Score: {gap['gap_score']:.4f}")
        print(f"  Research Opportunity: {gap['research_opportunity_score']:.4f}")
        print(f"  Density: {gap['density']:.4f}, Isolation: {gap['isolation']:.4f}, SAE Error: {gap['sae_reconstruction_error']:.4f}, Baseline IF: {gap['baseline_iso_forest_anomaly']:.4f}")
