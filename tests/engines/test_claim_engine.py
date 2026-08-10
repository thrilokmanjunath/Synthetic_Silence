import pytest
from unittest.mock import MagicMock, patch
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models import Base, LLMInteraction, Claim
from engines.claim_engine.extractor import ClaimIntelligenceEngine, ClaimExtractionOutput, ExtractedClaim

@pytest.fixture
def db_session():
    engine = create_engine('sqlite:///:memory:')
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()

@patch('engines.claim_engine.extractor.genai.Client')
def test_claim_extraction(mock_client_cls, db_session):
    # Setup mock interaction
    interaction = LLMInteraction(
        user_prompt="Who is Ada Lovelace?",
        llm_response="Ada Lovelace was an English mathematician. She is considered the first computer programmer."
    )
    db_session.add(interaction)
    db_session.commit()

    # Mock the LLM response
    mock_client = MagicMock()
    mock_client_cls.return_value = mock_client
    
    mock_response = MagicMock()
    mock_response.parsed = ClaimExtractionOutput(
        claims=[
            ExtractedClaim(text="Ada Lovelace was an English mathematician.", claim_type="Factual"),
            ExtractedClaim(text="Ada Lovelace is considered the first computer programmer.", claim_type="Factual")
        ]
    )
    mock_client.models.generate_content.return_value = mock_response

    # Run engine
    engine = ClaimIntelligenceEngine(db_session)
    extracted_claims = engine.extract_claims(interaction)

    # Asserts
    assert len(extracted_claims) == 2
    assert extracted_claims[0].text == "Ada Lovelace was an English mathematician."
    assert extracted_claims[0].claim_type == "Factual"
    assert extracted_claims[0].interaction_id == interaction.id
    
    # Verify DB persistence
    saved_claims = db_session.query(Claim).filter_by(interaction_id=interaction.id).all()
    assert len(saved_claims) == 2
