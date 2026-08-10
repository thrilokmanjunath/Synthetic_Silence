import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engines.knowledge_void.void_detector import GapDetector
from database.models import Base, Paper

@pytest.fixture
def detector():
    detector = GapDetector(db_url="sqlite:///:memory:")
    Base.metadata.create_all(detector.engine)
    return detector

def test_gap_detection_logic(detector):
    # Insert mock papers to DB so gap detector can find them
    session = detector.Session()
    session.add(Paper(title="Paper 1", abstract="Generative models", year=2024))
    session.add(Paper(title="Paper 2", abstract="Transformers", year=2023))
    session.add(Paper(title="Paper 3", abstract="Latent space", year=2022))
    session.add(Paper(title="Paper 4", abstract="Reinforcement learning", year=2021))
    session.add(Paper(title="Paper 5", abstract="Data alignment", year=2020))
    session.commit()
    
    mock_topics = [
        ["generative", "models", "evaluation"],
        ["topological", "analysis", "voids"]
    ]
    mock_dist = np.array([
        [0.9, 0.1],
        [0.5, 0.5],
        [0.2, 0.8]
    ])
    
    results = detector.detect_gaps(mock_topics, mock_dist)
    
    # Assert we get a result for each topic
    assert len(results) == 2
    
    # Assert all keys are present
    keys = ["topic_idx", "keywords", "density", "isolation", "sae_reconstruction_error", "baseline_iso_forest_anomaly", "gap_score", "research_opportunity_score"]
    for res in results:
        for k in keys:
            assert k in res
            
    session.close()
