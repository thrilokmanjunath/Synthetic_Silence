import uuid
from typing import List, Optional
from datetime import datetime, UTC
from sqlalchemy import Column, String, Integer, Float, Text, Boolean, ForeignKey, DateTime, Table
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()

# ==========================================
# V2 PLATFORM MODELS (Explainable Hallucination)
# ==========================================

class LLMInteraction(Base):
    """Stores the overarching user query and the LLM's response."""
    __tablename__ = 'llm_interactions'
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    user_prompt = Column(Text, nullable=False)
    llm_response = Column(Text, nullable=False)
    model_name = Column(String, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(UTC))
    
    claims = relationship("Claim", back_populates="interaction")
    hallucinations = relationship("Hallucination", back_populates="interaction")
    trust_score = relationship("TrustScore", back_populates="interaction", uselist=False)

class Claim(Base):
    """An atomic, verifiable statement extracted from the LLM response."""
    __tablename__ = 'claims'
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    interaction_id = Column(String, ForeignKey('llm_interactions.id'))
    text = Column(Text, nullable=False)
    claim_type = Column(String, nullable=False)
    
    interaction = relationship("LLMInteraction", back_populates="claims")
    evidence = relationship("Evidence", back_populates="claim")
    reasoning_steps = relationship("ReasoningStep", back_populates="claim")

class Evidence(Base):
    """External retrieved data to support or refute a claim."""
    __tablename__ = 'evidence'
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    claim_id = Column(String, ForeignKey('claims.id'))
    source = Column(String, nullable=False)
    url = Column(String, nullable=True)
    snippet = Column(Text, nullable=False)
    support_score = Column(Float, nullable=False)
    
    claim = relationship("Claim", back_populates="evidence")

class KnowledgeVoid(Base):
    """Detected mathematical void where evidence should exist but does not."""
    __tablename__ = 'knowledge_voids'
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    claim_id = Column(String, ForeignKey('claims.id'))
    void_description = Column(Text, nullable=False)
    sae_reconstruction_error = Column(Float, nullable=False)
    isolation_score = Column(Float, nullable=False)

class ReasoningStep(Base):
    """A logical hop the LLM made that might be unsupported."""
    __tablename__ = 'reasoning_steps'
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    claim_id = Column(String, ForeignKey('claims.id'))
    premise = Column(Text, nullable=False)
    conclusion = Column(Text, nullable=False)
    is_valid = Column(Boolean, nullable=False)
    flaw_type = Column(String, nullable=True)
    
    claim = relationship("Claim", back_populates="reasoning_steps")

class Hallucination(Base):
    """The final classification of a detected hallucination."""
    __tablename__ = 'hallucinations'
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    interaction_id = Column(String, ForeignKey('llm_interactions.id'))
    category = Column(String, nullable=False)
    severity = Column(String, nullable=False)
    explanation = Column(Text, nullable=False)
    
    interaction = relationship("LLMInteraction", back_populates="hallucinations")

class TrustScore(Base):
    """Aggregated trustworthiness metrics for the entire interaction."""
    __tablename__ = 'trust_scores'
    
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    interaction_id = Column(String, ForeignKey('llm_interactions.id'))
    overall_score = Column(Float, nullable=False)
    evidence_coverage = Column(Float, nullable=False)
    reasoning_validity = Column(Float, nullable=False)
    
    interaction = relationship("LLMInteraction", back_populates="trust_score")


# ==========================================
# LEGACY V1 MODELS (Preserved for internal pipeline steps)
# ==========================================

paper_author_association = Table(
    'paper_author', Base.metadata,
    Column('paper_id', String, ForeignKey('papers.id'), primary_key=True),
    Column('author_id', String, ForeignKey('authors.id'), primary_key=True)
)

class Author(Base):
    __tablename__ = 'authors'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String, nullable=False, unique=True)
    affiliation = Column(String, nullable=True)
    papers = relationship("Paper", secondary=paper_author_association, back_populates="authors")

class Topic(Base):
    __tablename__ = 'topics'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    keywords = Column(String, nullable=False)

class PaperTopic(Base):
    __tablename__ = 'paper_topics'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    paper_id = Column(String, ForeignKey('papers.id'))
    topic_id = Column(String, ForeignKey('topics.id'))
    score = Column(Float)

class Paper(Base):
    __tablename__ = 'papers'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    title = Column(String, nullable=False)
    abstract = Column(Text, nullable=True)
    year = Column(Integer, nullable=True)
    citation_count = Column(Integer, default=0)
    doi = Column(String, nullable=True)
    venue = Column(String, nullable=True)
    pdf_path = Column(String, nullable=True)
    from sqlalchemy import JSON
    raw_metadata = Column(JSON, nullable=True)
    authors = relationship("Author", secondary=paper_author_association, back_populates="papers")

class LegacyKnowledgeGap(Base):
    __tablename__ = 'legacy_knowledge_gaps'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    title = Column(String, nullable=False)
    gap_score = Column(Float, nullable=False)
    isolation_score = Column(Float, nullable=False)
    status = Column(String, default="Candidate")

# ==========================================
# V3 DYNAMIC KNOWLEDGE GRAPH MODELS
# ==========================================

class Concept(Base):
    __tablename__ = 'kg_concepts'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String, nullable=False, unique=True)
    description = Column(Text, nullable=True)

class Institution(Base):
    __tablename__ = 'kg_institutions'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String, nullable=False, unique=True)
    country = Column(String, nullable=True)

class Dataset(Base):
    __tablename__ = 'kg_datasets'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String, nullable=False, unique=True)
    url = Column(String, nullable=True)
    description = Column(Text, nullable=True)

class Method(Base):
    __tablename__ = 'kg_methods'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String, nullable=False, unique=True)
    description = Column(Text, nullable=True)

class Contradiction(Base):
    """Explicitly models a semantic contradiction between two claims or papers."""
    __tablename__ = 'kg_contradictions'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    description = Column(Text, nullable=False)
    severity = Column(Float, nullable=False, default=1.0)

class GraphEdge(Base):
    """
    Universal edge for the Dynamic Knowledge Graph.
    Connects any two UUIDs (Claim, Paper, Concept, etc.) with a typed relationship.
    Supported types: SUPPORTS, CONTRADICTS, CITES, DERIVED_FROM, MENTIONS, GENERALIZES, SPECIALIZES
    """
    __tablename__ = 'kg_edges'
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    source_id = Column(String, nullable=False, index=True)
    target_id = Column(String, nullable=False, index=True)
    edge_type = Column(String, nullable=False, index=True)
    weight = Column(Float, default=1.0)
    
    from sqlalchemy import JSON
    attributes = Column(JSON, nullable=True)

