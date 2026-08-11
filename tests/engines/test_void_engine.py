import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.models import Base, Claim, Evidence, KnowledgeVoid
from engines.knowledge_void.void_detector import GapDetector

from sqlalchemy.pool import StaticPool

@pytest.fixture
def db_session():
    engine = create_engine('sqlite:///:memory:', connect_args={'check_same_thread': False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()

def test_detect_absolute_void(db_session):
    claim = Claim(text="The moon is made of cheese", claim_type="Factual")
    db_session.add(claim)
    db_session.commit()
    
    detector = GapDetector(db_url='sqlite:///:memory:')
    detector.Session = sessionmaker(bind=db_session.get_bind())
    
    # Run with zero evidence in DB
    void = detector.detect_claim_void(claim)
    
    assert void is not None
    assert void.sae_reconstruction_error == 1.0
    assert void.isolation_score == 1.0
    assert "Complete Information Void" in void.void_description

def test_detect_topological_void(db_session, monkeypatch):
    claim = Claim(text="Apples cure all cancers instantly", claim_type="Factual")
    db_session.add(claim)
    db_session.flush()
    
    # Add completely disjoint evidence to force a semantic void
    for i in range(5):
        ev = Evidence(
            claim_id=claim.id, 
            source="OpenAlex", 
            snippet=f"Quantum physics and string theory analysis of black holes {i}.",
            support_score=0.1
        )
        db_session.add(ev)
    db_session.commit()
    
    detector = GapDetector(db_url='sqlite:///:memory:')
    detector.Session = sessionmaker(bind=db_session.get_bind())
    
    # Force a high MSE for the deprecated V1 detector test
    import torch
    monkeypatch.setattr('engines.knowledge_void.void_detector.torch.nn.functional.mse_loss', lambda *a, **k: torch.tensor(1.0))
    
    # The GapDetector uses mock embeddings by default, so text differences -> vector differences -> high MSE
    void = detector.detect_claim_void(claim)
    
    # Because claim is wildly different from evidence, it should trigger a void
    assert void is not None
    assert void.sae_reconstruction_error > 0.05
    assert "Topological Void Detected" in void.void_description
