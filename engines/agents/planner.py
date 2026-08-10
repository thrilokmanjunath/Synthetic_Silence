import logging
from typing import List, Optional
from .core import Agent, Message
from core.llm.provider import LLMProvider, ProviderConfig, create_provider
from pydantic import BaseModel

logger = logging.getLogger("PlannerAgent")

class ExecutionPlan(BaseModel):
    requires_retrieval: bool
    requires_mathematical_validation: bool
    target_agents: list[str]
    reasoning: str

class PlannerAgent(Agent):
    """
    Analyzes the initial user query and LLM response to determine the execution DAG.
    Decides if Evidence Retrieval, TDA, or Logical verification is needed.
    """
    def __init__(self, provider_config: ProviderConfig):
        super().__init__(name="planner")
        self.llm = create_provider(provider_config)
        
    async def process(self, message: Message) -> Optional[List[Message]]:
        payload = message.payload
        prompt = payload.get("user_prompt", "")
        response = payload.get("llm_response", "")
        
        analysis_prompt = f"""
        Analyze the following interaction.
        Determine the required validation steps for the LLM response.
        
        User Prompt: {prompt}
        LLM Response: {response}
        
        Output a structured JSON plan indicating if we need retrieval, math validation, etc.
        Available target downstream agents: 'claim_intelligence', 'hallucination'.
        """
        
        plan = await self.llm.agenerate(analysis_prompt, schema=ExecutionPlan)
        logger.info(f"Planner generated plan: {plan.reasoning}")
        
        # Route to Claim Intelligence first if there are facts to verify
        return [
            Message(
                source=self.name,
                target="claim_intelligence",
                payload={"interaction_id": payload.get("interaction_id"), "plan": plan.model_dump()}
            )
        ]
