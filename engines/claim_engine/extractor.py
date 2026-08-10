import os
import logging
from typing import List
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

from database.models import LLMInteraction, Claim

logger = logging.getLogger("ClaimEngine")
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

class ExtractedClaim(BaseModel):
    text: str = Field(description="The atomic, verifiable statement extracted from the text.")
    claim_type: str = Field(description="The type of claim: 'Factual', 'Predictive', 'Speculative', or 'Opinion'.")

class ClaimExtractionOutput(BaseModel):
    claims: list[ExtractedClaim] = Field(description="List of all extracted atomic claims.")

class ClaimIntelligenceEngine:
    def __init__(self, db_session):
        self.session = db_session
        self.api_key = os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            logger.warning("GEMINI_API_KEY is not set. Claim extraction will fail unless mocked.")
        self.client = genai.Client(api_key=self.api_key)

    def extract_claims(self, interaction: LLMInteraction) -> List[Claim]:
        """
        Analyzes the LLM response and extracts verifiable claims.
        """
        logger.info(f"Extracting claims for interaction ID: {interaction.id}")
        
        prompt = f"""
        Analyze the following text and extract all atomic, independently verifiable claims.
        Break down complex sentences into individual facts.
        
        Text to analyze:
        {interaction.llm_response}
        """

        try:
            response = self.client.models.generate_content(
                model='gemini-2.0-flash',
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ClaimExtractionOutput,
                ),
            )
            
            parsed_output = response.parsed
            
            db_claims = []
            for extracted in parsed_output.claims:
                claim = Claim(
                    interaction_id=interaction.id,
                    text=extracted.text,
                    claim_type=extracted.claim_type
                )
                db_claims.append(claim)
                self.session.add(claim)
                
            logger.info(f"Successfully extracted {len(db_claims)} claims.")
            return db_claims
            
        except Exception as e:
            logger.error(f"Failed to extract claims: {e}")
            return []
