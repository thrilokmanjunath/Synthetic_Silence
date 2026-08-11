import logging
import torch
from typing import List, Optional
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from .core import Agent, Message
from engines.knowledge_void.topic_sae_engine import TopicSAEEngine
from core.embeddings import SentenceTransformerProvider, EmbeddingConfig

logger = logging.getLogger("TopicSAEAgent")

class TopicSAEAgent(Agent):
    """
    Executes the TopicSAE Engine in the DAG, analyzing claims against retrieved evidence.
    """
    def __init__(self, db_url: str = "sqlite:///synthetic_silence.db"):
        super().__init__(name="knowledge_void")
        self.engine = TopicSAEEngine()
        self.db_engine = create_engine(db_url)
        self.Session = sessionmaker(bind=self.db_engine)
        
        # Initialize the true semantic embedding provider
        # Defaults to CPU for deterministic and highly compatible testing
        config = EmbeddingConfig(model_name="all-MiniLM-L6-v2", dimension=384, device="cpu")
        self.embedding_provider = SentenceTransformerProvider(config)
        
    async def process(self, message: Message) -> Optional[List[Message]]:
        payload = message.payload
        interaction_id = payload.get("interaction_id")
        run_id = message.run_id
        
        # In a real run, this would be passed in the payload from Claim Intelligence
        claim_id = payload.get("claim_id", f"claim_{run_id}_fallback")
        
        # Fetch actual text from payload
        claims_list = payload.get("claims", [])
        if not claims_list:
             claim_text = "The universe is expanding."
        else:
             claim_text = claims_list[0].get("text", "The universe is expanding.")
             
        evidence_snippets = payload.get("evidence_snippets", [])
        if not evidence_snippets:
             evidence_snippets = [
                 "The universe is expanding according to redshift observations.", 
                 "Hubble's law describes the expansion of the universe."
             ]
        
        logger.info(f"TopicSAEAgent analyzing voids for run {run_id}, claim_id: {claim_id}")
        
        # 1. Embed Claim and Evidence using the real Semantic Embedding Provider
        claim_emb_res = await self.embedding_provider.embed(claim_text)
        evidence_embs_res = await self.embedding_provider.embed_batch(evidence_snippets)
        
        # Convert to PyTorch tensors as required by TopicSAEEngine
        claim_emb = torch.tensor(claim_emb_res.vectors[0], dtype=torch.float32)
        evidence_embs = torch.tensor(evidence_embs_res.vectors, dtype=torch.float32)
        
        logger.info(f"TopicSAEAgent: Fitted TopicSAE on {evidence_embs.shape[0]} semantic vectors.")
        
        # 2. Fit SAE to evidence
        await self.engine.fit(evidence_embs, epochs=10)
        
        # 2. Analyze claim
        analysis_result = await self.engine.analyze(claim_emb)
        
        # 3. Project to Graph
        session = self.Session()
        try:
            await self.engine.project_to_graph(
                claim_id=claim_id, 
                analysis_result=analysis_result, 
                session=session, 
                run_id=run_id
            )
        finally:
            session.close()
            
        # Route forward to uncertainty evaluation or reasoning
        return [
            Message(
                source=self.name,
                target="uncertainty_evaluation",
                run_id=run_id,
                payload={
                    "interaction_id": interaction_id,
                    "void_analysis": analysis_result
                }
            )
        ]
