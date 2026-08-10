import pytest
from unittest.mock import patch, MagicMock
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engines.retrieval_engine.retriever import AcademicHarvester
from database.models import Base

@pytest.fixture
def harvester():
    # Use an in-memory DB for testing
    harvester = AcademicHarvester(db_url="sqlite:///:memory:")
    Base.metadata.create_all(harvester.engine)
    return harvester

@patch('requests.get')
def test_harvest_openalex_mocked(mock_get, harvester):
    # Mock OpenAlex response
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "results": [
            {
                "title": "Mock Generative AI Paper",
                "doi": "10.mock/123",
                "publication_year": 2024,
                "cited_by_count": 5,
                "abstract_inverted_index": {"AI": [0], "is": [1], "great": [2]}
            }
        ]
    }
    mock_get.return_value = mock_response
    
    count = harvester.harvest_openalex("mock query", limit=1)
    assert count == 1
    
    session = harvester.Session()
    from database.models import Paper
    papers = session.query(Paper).all()
    assert len(papers) == 1
    assert papers[0].title == "Mock Generative AI Paper"
    assert papers[0].abstract == "AI is great"
    session.close()
