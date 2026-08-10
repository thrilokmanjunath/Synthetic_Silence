import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.models import Base, Paper, Author

@pytest.fixture
def session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()

def test_paper_author_relationship(session):
    author = Author(name="Jane Doe", affiliation="University of Science")
    paper = Paper(
        title="Generative AI Overview",
        abstract="A comprehensive overview.",
        year=2024,
        citation_count=10,
        doi="10.1234/5678"
    )
    paper.authors.append(author)
    session.add(paper)
    session.commit()
    
    saved_paper = session.query(Paper).first()
    assert saved_paper.title == "Generative AI Overview"
    assert len(saved_paper.authors) == 1
    assert saved_paper.authors[0].name == "Jane Doe"
