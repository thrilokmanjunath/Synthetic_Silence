import logging
from typing import List, Optional
from .core import Agent, Message

logger = logging.getLogger("EvidenceRetrievalAgent")

class EvidenceRetrievalAgent(Agent):
    """
    Interfaces with external academic APIs and internal dense stores 
    to retrieve evidence supporting or refuting claims.
    """
    def __init__(self):
        super().__init__(name="evidence_retrieval")
        
    async def process(self, message: Message) -> Optional[List[Message]]:
        claims = message.payload.get("claims", [])
        interaction_id = message.payload.get("interaction_id")
        run_id = message.run_id
        
        logger.info(f"EvidenceRetrieval Agent retrieving evidence for {len(claims)} claims [Run: {run_id}].")
        
        # We'll generate stub evidence here since we don't have OpenAlex set up for Phase A0.
        # In a real environment, we would use API results.
        evidence_snippets = []
        for claim in claims:
            c_text = claim.get("text", "")
            evidence_snippets.append(f"Research indicates that {c_text.lower()}")
            evidence_snippets.append(f"A recent study contradicts the premise of {c_text.lower()}")
            evidence_snippets.append(f"Empirical data supports the finding: {c_text}")
            
        return [
            Message(
                source=self.name,
                target="knowledge_void", # Target the TDA/Void detector next
                run_id=run_id,
                payload={
                    "interaction_id": interaction_id,
                    "retrieved_evidence_count": len(evidence_snippets),
                    "claims": claims,
                    "evidence_snippets": evidence_snippets
                }
            )
        ]
