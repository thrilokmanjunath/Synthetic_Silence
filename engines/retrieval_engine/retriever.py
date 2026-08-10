import time
import requests
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from sqlalchemy.orm import sessionmaker
from sqlalchemy import create_engine, select
import sys
import os
import logging
from tenacity import retry, wait_exponential, stop_after_attempt

# Add workspace to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.models import Paper, Author, PaperTopic, Topic, Claim, Evidence

logger = logging.getLogger(__name__)

class AcademicHarvester:
    """
    Harvester that queries OpenAlex, arXiv, and PubMed APIs for research papers.
    Handles rate-limiting, error retries, abstract reconstruction, and DB inserts.
    """
    
    def __init__(self, db_url: str = "sqlite:///synthetic_silence.db", polite_email: str = "researcher@example.com"):
        self.engine = create_engine(db_url)
        self.Session = sessionmaker(bind=self.engine)
        self.polite_email = polite_email
        self.headers = {
            "User-Agent": f"SyntheticSilenceHarvester/1.0 (mailto:{polite_email})"
        }

    def reconstruct_abstract(self, inverted_index: Optional[dict]) -> str:
        """Reconstruct abstract string from OpenAlex's inverted index representation."""
        if not inverted_index:
            return ""
        try:
            word_pos = []
            for word, positions in inverted_index.items():
                for pos in positions:
                    word_pos.append((pos, word))
            word_pos.sort()
            return " ".join([word for pos, word in word_pos])
        except Exception as e:
            logger.error(f"Error reconstructing abstract: {e}")
            return ""

    @retry(wait=wait_exponential(multiplier=1, min=2, max=10), stop=stop_after_attempt(3))
    def _fetch_openalex(self, url: str, params: dict) -> requests.Response:
        response = requests.get(url, params=params, headers=self.headers, timeout=15)
        response.raise_for_status()
        return response

    def harvest_openalex(self, query: str = "generative AI", limit: int = 50) -> int:
        logger.info(f"Querying OpenAlex for: '{query}'...")
        base_url = "https://api.openalex.org/works"
        
        params = {
            "search": query,
            "filter": "publication_year:>2017",
            "per_page": min(limit, 50),
            "cursor": "*"
        }
        
        session = self.Session()
        papers_added = 0
        
        try:
            response = self._fetch_openalex(base_url, params)
            data = response.json()
            results = data.get("results", [])
            
            for work in results:
                doi = work.get("doi")
                if doi:
                    existing = session.scalar(select(Paper).where(Paper.doi == doi))
                    if existing:
                        continue
                
                title = work.get("title")
                if not title:
                    continue
                
                abstract_index = work.get("abstract_inverted_index")
                abstract = self.reconstruct_abstract(abstract_index)
                
                year = int(work.get("publication_year", 2018))
                citations = int(work.get("cited_by_count", 0))
                
                venue_obj = work.get("primary_location", {}).get("source", {})
                venue = venue_obj.get("display_name") if venue_obj else "Unknown Venue"
                
                pdf_link = work.get("primary_location", {}).get("pdf_url")
                
                paper = Paper(
                    title=title,
                    abstract=abstract,
                    year=year,
                    citation_count=citations,
                    doi=doi,
                    venue=venue,
                    pdf_path=pdf_link,
                    raw_metadata=work
                )
                session.add(paper)
                
                authorships = work.get("authorships", [])
                for authorship in authorships:
                    author_data = authorship.get("author", {})
                    author_name = author_data.get("display_name")
                    if author_name:
                        author = session.query(Author).filter_by(name=author_name).first()
                        if not author:
                            author = Author(
                                name=author_name,
                                affiliation=authorship.get("institutions", [{}])[0].get("display_name") if authorship.get("institutions") else None
                            )
                            session.add(author)
                        paper.authors.append(author)
                papers_added += 1
                
                if papers_added >= limit:
                    break
                    
            session.commit()
            logger.info(f"Successfully ingested {papers_added} papers from OpenAlex.")
            return papers_added
        except Exception as e:
            session.rollback()
            logger.error(f"Error during OpenAlex harvesting: {e}")
            return 0
        finally:
            session.close()

    @retry(wait=wait_exponential(multiplier=1, min=2, max=10), stop=stop_after_attempt(3))
    def _fetch_arxiv(self, url: str, params: dict) -> requests.Response:
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        return response

    def harvest_arxiv(self, query: str = "generative AI", limit: int = 50) -> int:
        logger.info(f"Querying arXiv for: '{query}'...")
        base_url = "http://export.arxiv.org/api/query"
        
        formatted_query = f'ti:"{query}" OR abs:"{query}"'
        params = {
            "search_query": formatted_query,
            "start": 0,
            "max_results": limit
        }
        
        session = self.Session()
        papers_added = 0
        
        try:
            response = self._fetch_arxiv(base_url, params)
            root = ET.fromstring(response.content)
            
            ns = {
                "atom": "http://www.w3.org/2005/Atom",
                "arxiv": "http://arxiv.org/schemas/atom"
            }
            
            for entry in root.findall("atom:entry", ns):
                title = entry.find("atom:title", ns).text.strip().replace("\n", " ")
                abstract = entry.find("atom:summary", ns).text.strip().replace("\n", " ")
                
                published_str = entry.find("atom:published", ns).text
                published_date = datetime.strptime(published_str, "%Y-%m-%dT%H:%M:%SZ")
                year = published_date.year
                
                if year < 2018:
                    continue
                
                arxiv_id = entry.find("atom:id", ns).text.split("/abs/")[-1].split("v")[0]
                doi = f"10.48550/arXiv.{arxiv_id}"
                
                existing = session.scalar(select(Paper).where(Paper.doi == doi))
                if existing:
                    continue
                
                pdf_link = None
                for link in entry.findall("atom:link", ns):
                    if link.attrib.get("title") == "pdf":
                        pdf_link = link.attrib.get("href")
                        
                paper = Paper(
                    title=title,
                    abstract=abstract,
                    year=year,
                    citation_count=0,
                    doi=doi,
                    venue="arXiv Preprint",
                    pdf_path=pdf_link,
                    raw_metadata={"arxiv_id": arxiv_id}
                )
                session.add(paper)
                
                for author_el in entry.findall("atom:author", ns):
                    name_el = author_el.find("atom:name", ns)
                    if name_el is not None:
                        author_name = name_el.text.strip()
                        author = session.query(Author).filter_by(name=author_name).first()
                        if not author:
                            author = Author(name=author_name)
                            session.add(author)
                        paper.authors.append(author)
                papers_added += 1
                
                if papers_added >= limit:
                    break
                    
            session.commit()
            logger.info(f"Successfully ingested {papers_added} papers from arXiv.")
            return papers_added
        except Exception as e:
            session.rollback()
            logger.error(f"Error during arXiv harvesting: {e}")
            return 0
        finally:
            session.close()

    @retry(wait=wait_exponential(multiplier=1, min=2, max=10), stop=stop_after_attempt(3))
    def _fetch_pubmed_search(self, url: str, params: dict) -> requests.Response:
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        return response
        
    @retry(wait=wait_exponential(multiplier=1, min=2, max=10), stop=stop_after_attempt(3))
    def _fetch_pubmed_fetch(self, url: str, params: dict) -> requests.Response:
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        return response

    def harvest_pubmed(self, query: str = "generative AI", limit: int = 50) -> int:
        """Query PubMed for biomedical literature relevant to the topic."""
        logger.info(f"Querying PubMed for: '{query}'...")
        search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        
        # 1. Search for IDs
        search_params = {
            "db": "pubmed",
            "term": f"{query} AND (\"2018\"[Date - Publication] : \"3000\"[Date - Publication])",
            "retmax": limit,
            "retmode": "json",
            "usehistory": "y"
        }
        
        session = self.Session()
        papers_added = 0
        
        try:
            search_res = self._fetch_pubmed_search(search_url, search_params)
            search_data = search_res.json().get("esearchresult", {})
            id_list = search_data.get("idlist", [])
            
            if not id_list:
                logger.info("No PubMed results found.")
                return 0
                
            # 2. Fetch details for IDs
            fetch_params = {
                "db": "pubmed",
                "id": ",".join(id_list),
                "retmode": "xml"
            }
            fetch_res = self._fetch_pubmed_fetch(fetch_url, fetch_params)
            root = ET.fromstring(fetch_res.content)
            
            for article_node in root.findall(".//PubmedArticle"):
                pmid = article_node.find(".//PMID").text
                doi = f"10.1038/pubmed.{pmid}" # Mock DOI pattern if no DOI found
                
                # Check actual DOI
                for article_id in article_node.findall(".//ArticleId"):
                    if article_id.attrib.get("IdType") == "doi":
                        doi = article_id.text
                        break
                        
                existing = session.scalar(select(Paper).where(Paper.doi == doi))
                if existing:
                    continue
                    
                title_node = article_node.find(".//ArticleTitle")
                title = title_node.text if title_node is not None else "Unknown Title"
                
                abstract_texts = article_node.findall(".//AbstractText")
                abstract = " ".join([node.text for node in abstract_texts if node.text])
                
                if not abstract:
                    continue
                    
                year_node = article_node.find(".//PubDate/Year")
                year = int(year_node.text) if year_node is not None else 2018
                
                journal_node = article_node.find(".//Title")
                venue = journal_node.text if journal_node is not None else "PubMed"
                
                paper = Paper(
                    title=title,
                    abstract=abstract,
                    year=year,
                    citation_count=0,
                    doi=doi,
                    venue=venue,
                    pdf_path=None,
                    raw_metadata={"pmid": pmid}
                )
                session.add(paper)
                
                author_list = article_node.findall(".//Author")
                for author_node in author_list:
                    last_name = author_node.find("LastName")
                    fore_name = author_node.find("ForeName")
                    if last_name is not None and fore_name is not None:
                        author_name = f"{fore_name.text} {last_name.text}"
                        author = session.query(Author).filter_by(name=author_name).first()
                        if not author:
                            author = Author(name=author_name)
                            session.add(author)
                        paper.authors.append(author)
                        
                papers_added += 1
                
                if papers_added >= limit:
                    break
                    
            session.commit()
            logger.info(f"Successfully ingested {papers_added} papers from PubMed.")
            return papers_added
            
        except Exception as e:
            session.rollback()
            logger.error(f"Error during PubMed harvesting: {e}")
            return 0
        finally:
            session.close()

    def retrieve_evidence_for_claim(self, claim: Claim, limit: int = 5) -> List[Evidence]:
        """
        V2 Platform Method: Searches OpenAlex for a specific LLM claim and saves Evidence objects.
        """
        logger.info(f"Retrieving evidence for claim ID: {claim.id}")
        base_url = "https://api.openalex.org/works"
        
        # Simple extraction of keywords from claim text (in production, use an LLM for keyword extraction)
        # We just use the first 50 characters to avoid huge URL queries for now
        query = claim.text[:50]
        
        params = {
            "search": query,
            "per_page": limit,
        }
        
        session = self.Session()
        evidence_list = []
        
        try:
            response = self._fetch_openalex(base_url, params)
            data = response.json()
            results = data.get("results", [])
            
            for work in results:
                title = work.get("title")
                if not title:
                    continue
                
                abstract_index = work.get("abstract_inverted_index")
                abstract = self.reconstruct_abstract(abstract_index)
                
                # We use the abstract as the snippet, or title if abstract is empty
                snippet = abstract if abstract else title
                url = work.get("doi") or work.get("primary_location", {}).get("pdf_url")
                
                evidence = Evidence(
                    claim_id=claim.id,
                    source="OpenAlex",
                    url=url,
                    snippet=snippet,
                    support_score=0.5  # Neutral default, updated by reasoning engine later
                )
                
                evidence_list.append(evidence)
                session.add(evidence)
                
            session.commit()
            for ev in evidence_list:
                session.refresh(ev)
            session.expunge_all()
            logger.info(f"Successfully retrieved and saved {len(evidence_list)} evidence pieces for claim {claim.id}.")
            return evidence_list
            
        except Exception as e:
            session.rollback()
            logger.error(f"Error during claim evidence retrieval: {e}")
            return []
        finally:
            session.close()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    harvester = AcademicHarvester()
    harvester.harvest_arxiv("large language model", limit=2)
    harvester.harvest_pubmed("large language model", limit=2)
