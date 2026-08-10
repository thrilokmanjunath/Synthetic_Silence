import logging
import torch
from typing import List, Optional
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from .core import Agent, Message
from engines.knowledge_void.topic_sae_engine import TopicSAEEngine
from core.embedding_layer import EmbeddingComparator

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
        self.comparator = EmbeddingComparator()
        self.comparator.mock_mode = True # Default mock for testing
        
    async def process(self, message: Message) -> Optional[List[Message]]:
        payload = message.payload
        interaction_id = payload.get("interaction_id")
        run_id = message.run_id
        
        # In a real run, this would be passed in the payload from Claim Intelligence
        claim_id = payload.get("claim_id", f"claim_{run_id}_fallback")
        
        logger.info(f"TopicSAEAgent analyzing voids for run {run_id}, claim_id: {claim_id}")
        
        # In a fully integrated semantic pipeline, we would fetch the true dense embeddings
        # for the extracted claim and retrieved evidence here (e.g. via SentenceTransformers).
        # We simulate the semantic manifold projection for this validation phase.
        claim_emb = torch.randn(384)
        evidence_embs = torch.randn(10, 384)
        
        # 1. Fit SAE to evidence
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
