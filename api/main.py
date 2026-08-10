import os
import sys
from typing import List, Optional
from fastapi import FastAPI, HTTPException, Depends
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from pydantic import BaseModel
import logging

# Append workspace to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.models import Base, LLMInteraction, Claim, Evidence, KnowledgeVoid
from engines.claim_engine.extractor import ClaimIntelligenceEngine
from engines.retrieval_engine.retriever import AcademicHarvester
from engines.knowledge_void.void_detector import GapDetector

# Configuration
DB_URL = os.environ.get("DATABASE_URL", "sqlite:///synthetic_silence_v2.db")
engine = create_engine(DB_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base.metadata.create_all(bind=engine)

logger = logging.getLogger("FastAPI")
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Explainable Hallucination Intelligence Platform API", version="2.0.0")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic Schemas for Requests/Responses
class AnalyzeRequest(BaseModel):
    prompt: str
    response: str
    model_name: Optional[str] = "unknown"

class VoidResponse(BaseModel):
    id: str
    void_description: str
    sae_reconstruction_error: float
    isolation_score: float

class EvidenceResponse(BaseModel):
    id: str
    source: str
    url: Optional[str]
    snippet: str
    support_score: float

class ClaimResponse(BaseModel):
    id: str
    text: str
    claim_type: str
    evidence: List[EvidenceResponse] = []
    knowledge_void: Optional[VoidResponse] = None

class InteractionResponse(BaseModel):
    id: str
    user_prompt: str
    llm_response: str
    model_name: Optional[str]
    claims: List[ClaimResponse] = []

# Dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.post("/api/v1/analyze", response_model=InteractionResponse)
def analyze_interaction(request: AnalyzeRequest, db: Session = Depends(get_db)):
    """Orchestrates the entire hallucination detection pipeline."""
    logger.info("Starting pipeline analysis...")
    
    # 1. Create Interaction
    interaction = LLMInteraction(
        user_prompt=request.prompt,
        llm_response=request.response,
        model_name=request.model_name
    )
    db.add(interaction)
    db.flush() # flush to get UUID

    # 2. Extract Claims
    claim_engine = ClaimIntelligenceEngine(db)
    claims = claim_engine.extract_claims(interaction)
    
    # Initialize Engines
    retriever = AcademicHarvester(db_url=DB_URL)
    retriever.Session = lambda: db # Override to use FastAPI session
    
    detector = GapDetector(db_url=DB_URL)
    detector.Session = lambda: db # Override to use FastAPI session

    for claim in claims:
        # 3. Retrieve Evidence
        evidence_list = retriever.retrieve_evidence_for_claim(claim, limit=3)
        
        # 4. Detect Voids
        void = detector.detect_claim_void(claim)

    db.commit()
    db.refresh(interaction)

    # 5. Build Response payload
    response_claims = []
    for c in claims:
        ev_resp = [EvidenceResponse(id=e.id, source=e.source, url=e.url, snippet=e.snippet, support_score=e.support_score) for e in c.evidence]
        
        # Manually query the void (since relationship is not one-to-one strictly in ORM yet)
        void_obj = db.query(KnowledgeVoid).filter(KnowledgeVoid.claim_id == c.id).first()
        void_resp = None
        if void_obj:
            void_resp = VoidResponse(
                id=void_obj.id, 
                void_description=void_obj.void_description,
                sae_reconstruction_error=void_obj.sae_reconstruction_error,
                isolation_score=void_obj.isolation_score
            )
            
        response_claims.append(ClaimResponse(
            id=c.id,
            text=c.text,
            claim_type=c.claim_type,
            evidence=ev_resp,
            knowledge_void=void_resp
        ))

    return InteractionResponse(
        id=interaction.id,
        user_prompt=interaction.user_prompt,
        llm_response=interaction.llm_response,
        model_name=interaction.model_name,
        claims=response_claims
    )

@app.get("/api/v1/interactions", response_model=List[InteractionResponse])
def get_interactions(db: Session = Depends(get_db)):
    """Fetch history of interactions"""
    interactions = db.query(LLMInteraction).order_by(LLMInteraction.created_at.desc()).limit(20).all()
    # Simple formatting for list
    result = []
    for interaction in interactions:
        result.append(InteractionResponse(
            id=interaction.id,
            user_prompt=interaction.user_prompt,
            llm_response=interaction.llm_response,
            model_name=interaction.model_name,
            claims=[] # Keep brief for list view
        ))
    return result

# Mount static dashboard at root
dashboard_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard")
if os.path.exists(dashboard_path):
    app.mount("/", StaticFiles(directory=dashboard_path, html=True), name="dashboard")
