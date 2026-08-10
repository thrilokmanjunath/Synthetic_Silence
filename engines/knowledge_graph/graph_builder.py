import re
import networkx as nx
from typing import List, Dict, Set, Tuple, Optional
from sqlalchemy.orm import Session
from sqlalchemy import select
import sys
import os

# Add workspace to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.models import Paper, Author

# A lightweight list of standard English stop words for robust cleaning without external downloads
STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "aren't", "as", "at",
    "be", "because", "been", "before", "being", "below", "between", "both", "but", "by", "can't", "cannot", "could",
    "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during", "each", "few", "for",
    "from", "further", "had", "hadn't", "has", "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's",
    "her", "here", "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i", "i'd", "i'll", "i'm",
    "i've", "if", "in", "into", "is", "isn't", "it", "it's", "its", "itself", "let's", "me", "more", "most", "mustn't",
    "my", "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours",
    "ourselves", "out", "over", "own", "same", "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't",
    "so", "some", "such", "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then", "there",
    "there's", "these", "they", "they'd", "they'll", "they're", "they've", "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were", "weren't",
    "what", "what's", "when", "when's", "where", "where's", "which", "while", "who", "who's", "whom", "why", "why's",
    "with", "won't", "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours", "yourself",
    "yourselves"
}

class TextPreprocessor:
    """Class to clean, normalize, and extract terms from text corpus."""
    
    def __init__(self):
        # Compiled patterns for speed
        self.html_pattern = re.compile(r"<[^>]+>")
        self.non_alpha_pattern = re.compile(r"[^a-zA-Z\s\-]")

    def clean_text(self, text: Optional[str]) -> str:
        """Strip HTML, non-alphabetic chars, and extra whitespace."""
        if not text:
            return ""
        # Remove HTML tags
        text = self.html_pattern.sub(" ", text)
        # Convert to lower case
        text = text.lower()
        # Keep only letters, hyphens, and spaces
        text = self.non_alpha_pattern.sub(" ", text)
        # Normalize whitespace
        return " ".join(text.split())

    def tokenize(self, text: str) -> List[str]:
        """Tokenize text and remove stopwords."""
        cleaned = self.clean_text(text)
        words = cleaned.split()
        return [w for w in words if w not in STOPWORDS and len(w) > 2]

    def extract_keywords(self, text: str, top_n: int = 10) -> List[str]:
        """Simple TF-based term extraction for document categorization fallback."""
        tokens = self.tokenize(text)
        freq = {}
        for token in tokens:
            freq[token] = freq.get(token, 0) + 1
        sorted_freq = sorted(freq.items(), key=lambda x: x[1], reverse=True)
        return [word for word, count in sorted_freq[:top_n]]


class GraphBuilder:
    """Builds reference, co-authorship, and topic network graphs from DB models."""

    def build_citation_graph(self, session: Session) -> nx.DiGraph:
        """Build directed citation graph from papers and references."""
        G = nx.DiGraph()
        
        # Load all papers
        papers = session.scalars(select(Paper)).all()
        for paper in papers:
            G.add_node(str(paper.id), title=paper.title, year=paper.year, citations=paper.citation_count)
            
        # Add citation edges
        for paper in papers:
            # We check raw_metadata referencing structures
            ref_dois = []
            if paper.raw_metadata and "referenced_works" in paper.raw_metadata:
                ref_ids = paper.raw_metadata["referenced_works"]
                # OpenAlex IDs look like: 'https://openalex.org/W2741809807'
                # Find matching papers in DB
                for ref_id in ref_ids:
                    # Query paper that has this OpenAlex ID
                    referenced = session.query(Paper).filter(Paper.raw_metadata["id"].as_string() == f'"{ref_id}"').first()
                    if referenced:
                        G.add_edge(str(paper.id), str(referenced.id))
                        
        print(f"Citation graph generated: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
        return G

    def build_coauthor_graph(self, session: Session) -> nx.Graph:
        """Build undirected graph of author collaborations."""
        G = nx.Graph()
        
        # Load all authors
        authors = session.scalars(select(Author)).all()
        for author in authors:
            G.add_node(str(author.id), name=author.name)
            
        # Query papers and add edges between co-authors
        papers = session.scalars(select(Paper)).all()
        for paper in papers:
            paper_authors = paper.authors
            for i in range(len(paper_authors)):
                for j in range(i + 1, len(paper_authors)):
                    u = str(paper_authors[i].id)
                    v = str(paper_authors[j].id)
                    if G.has_edge(u, v):
                        G[u][v]["weight"] += 1
                    else:
                        G.add_edge(u, v, weight=1)
                        
        print(f"Co-author graph generated: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
        return G

if __name__ == "__main__":
    # Test cleaning
    preprocessor = TextPreprocessor()
    test_abstract = "<h3>Deep Learning for NLP</h3> This is a review of <b>Transformer</b> networks for machine translation."
    cleaned = preprocessor.clean_text(test_abstract)
    tokens = preprocessor.tokenize(test_abstract)
    keywords = preprocessor.extract_keywords(test_abstract, top_n=3)
    
    print(f"Cleaned: '{cleaned}'")
    print(f"Tokens: {tokens}")
    print(f"Keywords: {keywords}")
