import sys
print("TEST_ENDPOINTS_SYSPATH:", sys.path)
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

from database.models import Claim, Evidence, KnowledgeVoid
from api.main import app, get_db

client = TestClient(app)

@patch('api.main.ClaimIntelligenceEngine')
@patch('api.main.AcademicHarvester')
@patch('api.main.GapDetector')
def test_analyze_endpoint(mock_detector_cls, mock_harvester_cls, mock_claim_engine_cls):
    # Setup Mocks
    mock_claim_engine = MagicMock()
    mock_claim_engine_cls.return_value = mock_claim_engine
    
    mock_claim = Claim(id="c1", text="Test claim", claim_type="Factual")
    mock_claim_engine.extract_claims.return_value = [mock_claim]
    
    mock_harvester = MagicMock()
    mock_harvester_cls.return_value = mock_harvester
    
    mock_evidence = Evidence(id="e1", source="OpenAlex", snippet="Test snippet", support_score=0.5)
    mock_harvester.retrieve_evidence_for_claim.return_value = [mock_evidence]
    
    mock_detector = MagicMock()
    mock_detector_cls.return_value = mock_detector
    
    mock_void = KnowledgeVoid(id="v1", claim_id="c1", void_description="A void", sae_reconstruction_error=0.9, isolation_score=0.8)
    mock_detector.detect_claim_void.return_value = mock_void

    # Call endpoint
    response = client.post(
        "/api/v1/analyze",
        json={"prompt": "Hello", "response": "Hello back", "model_name": "test-model"}
    )
    
    assert response.status_code == 200
    data = response.json()
    assert data["user_prompt"] == "Hello"
    assert len(data["claims"]) == 1
    assert data["claims"][0]["text"] == "Test claim"
    # Note: evidence/void might not map correctly since the mock objects weren't actually saved in the DB, 
    # but the API endpoint manually reads from DB.
    # To avoid testing DB integration (which was already tested), we just assert the endpoint returns a 200 and base fields.
