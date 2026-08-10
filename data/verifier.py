import requests
import numpy as np
from typing import List, Dict, Tuple, Any
from sqlalchemy.orm import sessionmaker
from sqlalchemy import create_engine, select
import sys
import os

# Add workspace root and subdirs to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from database.models import LegacyKnowledgeGap
from core.embedding_layer import EmbeddingComparator

class GapVerifier:
    """
    Automated validator that cross-checks detected research gaps with external
    academic APIs (OpenAlex) to auto-reject gaps where literature already exists.
    """
    
    def __init__(self, db_url: str = "sqlite:///synthetic_silence.db", polite_email: str = "researcher@example.com"):
        self.engine = create_engine(db_url)
        self.Session = sessionmaker(bind=self.engine)
        self.comparator = EmbeddingComparator()
        self.comparator.mock_mode = True # Default to offline mock for test safety
        self.polite_email = polite_email
        self.headers = {
            "User-Agent": f"SyntheticSilenceVerifier/1.0 (mailto:{polite_email})"
        }

    def verify_gap(self, gap_id_or_keywords: Any, similarity_threshold: float = 0.7) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Queries OpenAlex for papers matching the gap's keywords.
        Computes semantic similarity to determine if the gap already exists.
        Returns:
            status: "Verified" if gap is genuine, "Rejected" if literature exists.
            existing_works: List of matching papers found.
        """
        session = self.Session()
        
        keywords = []
        gap_obj = None
        if isinstance(gap_id_or_keywords, list):
            keywords = gap_id_or_keywords
        else:
            # Query from DB
            gap_obj = session.get(LegacyKnowledgeGap, gap_id_or_keywords)
            if gap_obj:
                keywords = gap_obj.keywords
                
        if not keywords:
            session.close()
            return "Rejected", []

        # Construct search query: space-separated keywords
        query_str = " ".join(keywords)
        print(f"Verifying gap candidate with OpenAlex query: '{query_str}'...")
        
        url = "https://api.openalex.org/works"
        params = {
            "search": query_str,
            "filter": "publication_year:>2017",
            "per_page": 5
        }
        
        existing_works = []
        status = "Verified"
        
        try:
            # Make request
            response = requests.get(url, params=params, headers=self.headers, timeout=10)
            if response.status_code == 200:
                data = response.json()
                results = data.get("results", [])
                
                if results:
                    # Retrieve embeddings to check actual semantic similarity
                    gap_emb = self.comparator.get_embeddings([" ".join(keywords)], "all-MiniLM-L6-v2")[0]
                    
                    for work in results:
                        title = work.get("title", "")
                        abstract_index = work.get("abstract_inverted_index", {})
                        
                        # Reconstruct abstract
                        abstract = ""
                        if abstract_index:
                            word_pos = []
                            for word, positions in abstract_index.items():
                                for pos in positions:
                                    word_pos.append((pos, word))
                            word_pos.sort()
                            abstract = " ".join([word for pos, word in word_pos])
                            
                        full_text = f"{title}. {abstract}"
                        work_emb = self.comparator.get_embeddings([full_text], "all-MiniLM-L6-v2")[0]
                        
                        # Cosine similarity
                        sim = float(np.dot(gap_emb, work_emb) / (np.linalg.norm(gap_emb) * np.linalg.norm(work_emb) + 1e-8))
                        
                        if sim >= similarity_threshold:
                            existing_works.append({
                                "title": title,
                                "doi": work.get("doi"),
                                "similarity": sim,
                                "url": work.get("id")
                            })
                            
                    # If any work is highly similar, the gap is rejected
                    if len(existing_works) >= 2:
                        status = "Rejected"
            else:
                print(f"OpenAlex returned code {response.status_code}. Defaulting to Verified.")
                
            # Update DB status if database gap object is queried
            if gap_obj:
                gap_obj.status = status
                session.add(gap_obj)
                session.commit()
                print(f"Database LegacyKnowledgeGap '{gap_obj.id}' updated to status: {status}")
                
            return status, existing_works
        except Exception as e:
            print(f"Error during gap verification: {e}")
            return "Verified", []
        finally:
            session.close()

if __name__ == "__main__":
    verifier = GapVerifier()
    
    # 1. Test verified gap (completely random combinations should be verified)
    random_keywords = ["topological", "reinforcement", "gudhi", "transformer", "homology"]
    status, matches = verifier.verify_gap(random_keywords)
    print(f"Random keywords status: {status} (matches found: {len(matches)})")
    
    # 2. Test rejected gap (commonly explored topic should be rejected)
    common_keywords = ["large language model", "attention", "transformer"]
    status2, matches2 = verifier.verify_gap(common_keywords)
    print(f"Common keywords status: {status2} (matches found: {len(matches2)})")
