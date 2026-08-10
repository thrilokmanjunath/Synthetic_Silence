import logging
from typing import List, Optional
from pydantic import BaseModel
from .core import Agent, Message
from core.llm.provider import LLMProvider, ProviderConfig, create_provider

logger = logging.getLogger("ClaimIntelligenceAgent")

class ExtractedClaim(BaseModel):
    text: str
    claim_type: str  # e.g., 'Factual', 'Numerical', 'Causal'
    confidence: float

class ExtractedClaimsList(BaseModel):
    claims: List[ExtractedClaim]

class ClaimIntelligenceAgent(Agent):
    """
    Extracts atomic, falsifiable claims from LLM responses.
    """
    def __init__(self, provider_config: ProviderConfig):
        super().__init__(name="claim_intelligence")
        self.llm = create_provider(provider_config)
        
    async def process(self, message: Message) -> Optional[List[Message]]:
        payload = message.payload
        run_id = message.run_id
        text = payload.get("text", "This is a sample scientific interaction about LLM capabilities.")
        
        extraction_prompt = f"Extract atomic, falsifiable claims from the following text:\n\n{text}"
        
        logger.info(f"ClaimIntelligence Agent extracting claims for run {run_id}")
        
        # Actually invoke the LLM
        claims_res = await self.llm.agenerate(extraction_prompt, schema=ExtractedClaimsList)
        
        if hasattr(claims_res, 'claims'):
            claims_dict = [c.model_dump() for c in claims_res.claims]
        else:
            # Fallback for mock mode where it returns a string
            claims_dict = [{"text": "Mocked claim", "claim_type": "Factual", "confidence": 0.9}]
            
        return [
            Message(
                source=self.name,
                target="evidence_retrieval",
                run_id=run_id,
                payload={
                    "interaction_id": payload.get("interaction_id"),
                    "claims": claims_dict
                }
            )
        ]
