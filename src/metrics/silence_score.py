"""
Core metrics for Synthetic Silence evaluation.

Implements:
- Silence Score S(q, r)
- Coverage Deficiency Index CDI
- Void Volume Score VVS
- Knowledge Topology metrics
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional


class SilenceScore:
    """
    Computes the Silence Score S(q, r) combining discriminator output,
    mutual information deficit, and SAE sparsity.
    """

    def __init__(self, alpha: float = 0.4, beta: float = 0.4, gamma: float = 0.2):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def __call__(
        self,
        disc_prob: torch.Tensor,
        nmi: torch.Tensor,
        sparsity_score: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute Silence Score.

        Args:
            disc_prob: Discriminator probability (batch,).
            nmi: Normalized mutual information (batch,).
            sparsity_score: SAE sparsity penalty (batch,).

        Returns:
            score: Silence score in [0, 1] (batch,).
        """
        score = (
            self.alpha * disc_prob +
            self.beta * (1.0 - nmi) +
            self.gamma * sparsity_score
        )
        return torch.clamp(score, 0.0, 1.0)


class CoverageDeficiencyIndex:
    """
    Computes Coverage Deficiency Index (CDI).

    Measures the proportion of expected information components
    that are missing from the response.
    """

    def __init__(self, similarity_threshold: float = 0.5, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.similarity_threshold = similarity_threshold
        # In production: load sentence transformer
        # self.sim_model = SentenceTransformer(model_name)
        self.model_name = model_name

    def compute_components(
        self,
        response: str,
        expected_components: List[str],
    ) -> Dict[str, float]:
        """
        Compute CDI for a single response.

        Args:
            response: Generated response text.
            expected_components: List of expected information components.

        Returns:
            Dictionary with CDI, per-component coverage, and missing components.
        """
        # In production: use sentence transformer embeddings
        # response_embedding = self.sim_model.encode(response)
        # component_embeddings = self.sim_model.encode(expected_components)
        # similarities = cosine_similarity(response_embedding, component_embeddings)

        # Placeholder: would use actual semantic similarity
        # For now, use simple substring matching as fallback
        similarities = []
        for comp in expected_components:
            # Simple heuristic: check if key terms from component appear in response
            comp_terms = set(comp.lower().split())
            resp_terms = set(response.lower().split())
            overlap = len(comp_terms & resp_terms) / len(comp_terms)
            similarities.append(overlap)

        similarities = np.array(similarities)
        covered = (similarities >= self.similarity_threshold).sum()
        cdi = 1.0 - (covered / len(expected_components))

        missing = [comp for comp, sim in zip(expected_components, similarities)
                   if sim < self.similarity_threshold]

        return {
            "cdi": cdi,
            "similarities": similarities.tolist(),
            "missing_components": missing,
            "num_expected": len(expected_components),
            "num_covered": int(covered),
        }

    def __call__(self, response: str, expected_components: List[str]) -> float:
        """Return CDI value only."""
        return self.compute_components(response, expected_components)["cdi"]


class VoidVolumeScore:
    """
    Computes Void Volume Score (VVS) in latent space.

    Measures the volume of regions where the response gradient
    with respect to query information is near zero.
    """

    def __init__(self, epsilon: float = 0.01, num_samples: int = 1000):
        self.epsilon = epsilon
        self.num_samples = num_samples

    def estimate_volume(
        self,
        encoder,
        query: torch.Tensor,
        latent_bounds: tuple = (-5, 5),
    ) -> float:
        """
        Estimate void volume by sampling in latent space.

        Args:
            encoder: Latent encoder model.
            query: Query tensor.
            latent_bounds: (min, max) for latent space sampling.

        Returns:
            vvs: Estimated void volume.
        """
        # Sample points in latent space
        dim = query.size(-1)
        samples = torch.rand(self.num_samples, dim) * (latent_bounds[1] - latent_bounds[0]) + latent_bounds[0]
        samples = samples.to(query.device)

        # Compute gradient of information w.r.t. latent
        samples.requires_grad = True

        # Approximate: measure how much z changes when perturbed
        # In practice, this would involve the full model gradient
        # Simplified: use norm of z as proxy
        with torch.enable_grad():
            z = samples
            # Compute a proxy for information content
            info_proxy = z.norm(dim=-1)  # Simplified proxy
            grad = torch.autograd.grad(info_proxy.sum(), samples, create_graph=False)[0]
            grad_norm = grad.norm(dim=-1)

        # Count void points (low gradient)
        void_points = (grad_norm < self.epsilon).sum().item()
        void_fraction = void_points / self.num_samples

        # Volume estimate: fraction * total volume
        total_volume = (latent_bounds[1] - latent_bounds[0]) ** dim
        vvs = void_fraction * total_volume

        return vvs


class KnowledgeTopology:
    """
    Computes Knowledge Topology (KT) metrics.

    Represents knowledge as a graph where nodes are information
    components and edges represent relationships.
    Measures structural gaps in the knowledge graph.
    """

    def __init__(self):
        pass

    def build_topology(
        self,
        components: List[str],
        relationships: List[tuple],
    ) -> dict:
        """
        Build knowledge topology graph.

        Args:
            components: List of information components (nodes).
            relationships: List of (comp_i, comp_j, weight) edges.

        Returns:
            Graph representation with metrics.
        """
        import networkx as nx

        G = nx.Graph()
        G.add_nodes_from(components)
        for c1, c2, w in relationships:
            G.add_edge(c1, c2, weight=w)

        # Compute topology metrics
        metrics = {
            "num_nodes": G.number_of_nodes(),
            "num_edges": G.number_of_edges(),
            "density": nx.density(G),
            "avg_clustering": nx.average_clustering(G),
            "num_connected_components": nx.number_connected_components(G),
        }

        # Check for articulation points (critical knowledge bridges)
        articulation_points = list(nx.articulation_points(G))
        metrics["num_articulation_points"] = len(articulation_points)
        metrics["articulation_points"] = articulation_points

        return {
            "graph": G,
            "metrics": metrics,
        }

    def compute_knowledge_gap(
        self,
        full_topology: dict,
        response_topology: dict,
    ) -> float:
        """
        Compute knowledge gap between full and response topologies.

        Args:
            full_topology: Topology for complete knowledge.
            response_topology: Topology for response knowledge.

        Returns:
            gap_score: Knowledge gap in [0, 1].
        """
        full_nodes = set(full_topology["graph"].nodes())
        response_nodes = set(response_topology["graph"].nodes())

        missing_nodes = full_nodes - response_nodes
        gap_score = len(missing_nodes) / len(full_nodes)

        return gap_score
