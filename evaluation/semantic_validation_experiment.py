import asyncio
import torch
import numpy as np
import logging
from core.embeddings import SentenceTransformerProvider, EmbeddingConfig
from src.models.silence_sae import SilenceSAE
import torch.nn.functional as F

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SemanticValidation")

async def run_experiment():
    logger.info("Initializing Embedding Provider...")
    config = EmbeddingConfig(model_name="all-MiniLM-L6-v2", dimension=384, device="cpu")
    provider = SentenceTransformerProvider(config)
    
    # --- Datasets ---
    coherent_texts = [
        "Neural networks learn representations.",
        "Deep learning uses layered neural architectures.",
        "Gradient descent optimizes neural network parameters.",
        "Backpropagation computes gradients in neural networks.",
        "Activation functions introduce non-linearity.",
        "Convolutional layers extract spatial features.",
        "Transformers rely on self-attention mechanisms.",
        "Recurrent networks process sequential data."
    ]
    
    heterogeneous_texts = [
        "The Roman Empire expanded across Europe.",
        "Photosynthesis converts light into chemical energy.",
        "A violin produces sound through vibrating strings.",
        "Volcanoes form from geological activity.",
        "Stock markets fluctuate based on economic news.",
        "Quantum mechanics describes subatomic particles.",
        "Renaissance art focused on realism and perspective.",
        "Cooking requires heat transfer and chemical reactions."
    ]
    
    # --- Experiment A: Coherent ---
    logger.info("Running Experiment A: Coherent Semantic Embeddings")
    coherent_res = await provider.embed_batch(coherent_texts)
    coherent_tensors = torch.tensor(coherent_res.vectors, dtype=torch.float32)
    
    sae_coherent = SilenceSAE(input_dim=384, feature_dim=1024, top_k=16)
    opt_a = torch.optim.Adam(sae_coherent.parameters(), lr=1e-2)
    for _ in range(50):
        opt_a.zero_grad()
        loss, _ = sae_coherent.compute_loss(coherent_tensors)
        loss.backward()
        opt_a.step()
        
    sae_coherent.eval()
    with torch.no_grad():
        a_coh, recon_coh, _ = sae_coherent(coherent_tensors)
        mse_coh = F.mse_loss(recon_coh, coherent_tensors).item()
        sparsity_coh = (a_coh > 0).float().sum(dim=-1).mean().item()
        logger.info(f"Coherent -> MSE: {mse_coh:.6f} | Active Features: {sparsity_coh}")

    # --- Experiment B: Heterogeneous ---
    logger.info("Running Experiment B: Heterogeneous Semantic Embeddings")
    het_res = await provider.embed_batch(heterogeneous_texts)
    het_tensors = torch.tensor(het_res.vectors, dtype=torch.float32)
    
    sae_het = SilenceSAE(input_dim=384, feature_dim=1024, top_k=16)
    opt_b = torch.optim.Adam(sae_het.parameters(), lr=1e-2)
    for _ in range(50):
        opt_b.zero_grad()
        loss, _ = sae_het.compute_loss(het_tensors)
        loss.backward()
        opt_b.step()
        
    sae_het.eval()
    with torch.no_grad():
        a_het, recon_het, _ = sae_het(het_tensors)
        mse_het = F.mse_loss(recon_het, het_tensors).item()
        sparsity_het = (a_het > 0).float().sum(dim=-1).mean().item()
        logger.info(f"Heterogeneous -> MSE: {mse_het:.6f} | Active Features: {sparsity_het}")

    # --- Experiment C: Random Control ---
    logger.info("Running Experiment C: Random Vector Control")
    torch.manual_seed(42)
    random_tensors = torch.randn(8, 384)
    # Normalize to match sentence-transformers scale
    random_tensors = F.normalize(random_tensors, p=2, dim=-1)
    
    sae_rand = SilenceSAE(input_dim=384, feature_dim=1024, top_k=16)
    opt_c = torch.optim.Adam(sae_rand.parameters(), lr=1e-2)
    for _ in range(50):
        opt_c.zero_grad()
        loss, _ = sae_rand.compute_loss(random_tensors)
        loss.backward()
        opt_c.step()
        
    sae_rand.eval()
    with torch.no_grad():
        a_rand, recon_rand, _ = sae_rand(random_tensors)
        mse_rand = F.mse_loss(recon_rand, random_tensors).item()
        sparsity_rand = (a_rand > 0).float().sum(dim=-1).mean().item()
        logger.info(f"Random Control -> MSE: {mse_rand:.6f} | Active Features: {sparsity_rand}")

    # --- Experiment D: Semantic Disruption (Shuffled Dimensions) ---
    logger.info("Running Experiment D: Semantic Disruption (Shuffled Dimensions)")
    shuffled_tensors = coherent_tensors.clone()
    # Shuffle the features of each vector individually to destroy semantic structure but keep magnitude
    for i in range(shuffled_tensors.shape[0]):
        shuffled_tensors[i] = shuffled_tensors[i][torch.randperm(384)]
        
    sae_shuf = SilenceSAE(input_dim=384, feature_dim=1024, top_k=16)
    opt_d = torch.optim.Adam(sae_shuf.parameters(), lr=1e-2)
    for _ in range(50):
        opt_d.zero_grad()
        loss, _ = sae_shuf.compute_loss(shuffled_tensors)
        loss.backward()
        opt_d.step()
        
    sae_shuf.eval()
    with torch.no_grad():
        a_shuf, recon_shuf, _ = sae_shuf(shuffled_tensors)
        mse_shuf = F.mse_loss(recon_shuf, shuffled_tensors).item()
        sparsity_shuf = (a_shuf > 0).float().sum(dim=-1).mean().item()
        logger.info(f"Shuffled Control -> MSE: {mse_shuf:.6f} | Active Features: {sparsity_shuf}")

if __name__ == "__main__":
    asyncio.run(run_experiment())
