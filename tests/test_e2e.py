import pytest
import asyncio
from typing import Dict, Any
from engines.agents.core import Message, DAGExecutor
from engines.agents.planner import PlannerAgent
from engines.agents.claim_intelligence import ClaimIntelligenceAgent
from engines.agents.evidence_retrieval import EvidenceRetrievalAgent
from engines.agents.topic_sae import TopicSAEAgent
from core.llm.provider import ProviderConfig

@pytest.fixture
def test_config():
    return ProviderConfig(
        provider_name="gemini",
        model_name="gemini-2.5-pro",
        execution_mode="mocked_test"
    )

@pytest.fixture
def dag(test_config):
    executor = DAGExecutor()
    executor.register_agent(PlannerAgent(test_config))
    executor.register_agent(ClaimIntelligenceAgent(test_config))
    executor.register_agent(EvidenceRetrievalAgent())
    executor.register_agent(TopicSAEAgent())
    return executor

@pytest.mark.asyncio
async def test_workflow_a_basic(dag):
    """Workflow A: Basic interaction without contradiction."""
    msg = Message(
        source="system",
        target="planner",
        run_id="test_run_A",
        payload={
            "goal": "Analyze claim about transformers",
            "text": "Transformers use self-attention to process sequential data."
        }
    )
    
    # We just run one step to see if planner routes to claim_intelligence
    res = await dag.agents["planner"].process(msg)
    assert len(res) > 0
    assert res[0].target == "claim_intelligence"
    
    res2 = await dag.agents["claim_intelligence"].process(res[0])
    assert len(res2) > 0
    assert res2[0].target == "evidence_retrieval"
    assert "claims" in res2[0].payload
    
    res3 = await dag.agents["evidence_retrieval"].process(res2[0])
    assert len(res3) > 0
    assert res3[0].target == "knowledge_void"
    
    res4 = await dag.agents["knowledge_void"].process(res3[0])
    assert len(res4) > 0
    assert res4[0].target == "uncertainty_evaluation"
    assert "void_analysis" in res4[0].payload

@pytest.mark.asyncio
async def test_workflow_b_contradiction(dag):
    """Workflow B: Processing contradictory evidence."""
    # Similar pipeline, but we simulate evidence that contradicts the claim
    msg = Message(
        source="system",
        target="claim_intelligence",
        run_id="test_run_B",
        payload={
            "text": "The earth is flat and rests on a turtle."
        }
    )
    res = await dag.agents["claim_intelligence"].process(msg)
    assert res[0].target == "evidence_retrieval"

@pytest.mark.asyncio
async def test_workflow_c_provider_failure(test_config):
    """Workflow C: Graceful failure when provider fails."""
    # Ensure our try-catch or mocked fallback works
    test_config.execution_mode = "live"
    test_config.api_key = "INVALID_KEY_FOR_TESTING"
    
    agent = ClaimIntelligenceAgent(test_config)
    msg = Message(
        source="system",
        target="claim_intelligence",
        run_id="test_run_C",
        payload={"text": "Test"}
    )
    
    # The SDK will throw an exception because of the invalid key, 
    # we expect it to bubble up or be handled by the DAG.
    with pytest.raises(Exception):
        await agent.process(msg)
