import pytest
from unittest.mock import MagicMock, patch
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models import Base, Claim, Evidence
from engines.retrieval_engine.retriever import AcademicHarvester

from sqlalchemy.pool import StaticPool

@pytest.fixture
def db_session():
    engine = create_engine('sqlite:///:memory:', connect_args={'check_same_thread': False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()

@patch('engines.retrieval_engine.retriever.requests.get')
def test_retrieve_evidence_for_claim(mock_get, db_session):
    # Setup database with claim
    claim = Claim(text="CRISPR was discovered in 1987.", claim_type="Factual")
    db_session.add(claim)
    db_session.commit()

    # Mock OpenAlex response
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "results": [
            {
                "title": "History of CRISPR",
                "abstract_inverted_index": {"CRISPR": [0], "discovered": [1], "in": [2], "1987": [3]},
                "doi": "10.1000/crispr"
            },
            {
                "title": "Another Paper",
                "abstract_inverted_index": None,
                "primary_location": {"pdf_url": "http://pdf.com"}
            }
        ]
    }
    mock_get.return_value = mock_response

    # Initialize harvester (use in-memory db URL)
    harvester = AcademicHarvester(db_url='sqlite:///:memory:')
    # Override session to use the test session
    harvester.Session = sessionmaker(bind=db_session.get_bind())

    # Act
    evidence_list = harvester.retrieve_evidence_for_claim(claim, limit=2)

    # Assert
    assert len(evidence_list) == 2
    assert evidence_list[0].source == "OpenAlex"
    assert evidence_list[0].url == "10.1000/crispr"
    # Reconstructed abstract checks sorting
    assert evidence_list[0].snippet == "CRISPR discovered in 1987"
    assert evidence_list[1].snippet == "Another Paper"

    # Verify DB persistence
    saved_evidence = db_session.query(Evidence).filter_by(claim_id=claim.id).all()
    assert len(saved_evidence) == 2
