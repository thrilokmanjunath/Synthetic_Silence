import numpy as np
import math
from typing import List, Dict, Tuple, Set, Optional
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.cluster import KMeans
import sys
import os

# Add models directory to path to prevent import shadowing with src/models
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from embedding_comparator import EmbeddingComparator

class TopicComparator:
    """
    Trains and compares topic modeling algorithms: LDA, NMF, and BERTopic (with fallbacks).
    Evaluates topic coherence, diversity, and NPMI.
    """

    def __init__(self, num_topics: int = 5, top_n_words: int = 10):
        self.num_topics = num_topics
        self.top_n_words = top_n_words

    def extract_top_words(self, model, feature_names: List[str], top_n: int) -> List[List[str]]:
        """Extract top words from a decomposition model's components."""
        topics = []
        for topic_idx, topic in enumerate(model.components_):
            top_features_ind = topic.argsort()[:-top_n - 1:-1]
            top_words = [feature_names[i] for i in top_features_ind]
            topics.append(top_words)
        return topics

    def run_lda(self, texts: List[str]) -> Tuple[List[List[str]], np.ndarray]:
        """Run Latent Dirichlet Allocation."""
        tf_vectorizer = CountVectorizer(stop_words='english', min_df=1)
        tf = tf_vectorizer.fit_transform(texts)
        feature_names = tf_vectorizer.get_feature_names_out()
        
        lda = LatentDirichletAllocation(
            n_components=self.num_topics,
            random_state=42,
            learning_method='online'
        )
        doc_topic_dist = lda.fit_transform(tf)
        topics = self.extract_top_words(lda, feature_names, self.top_n_words)
        return topics, doc_topic_dist

    def run_nmf(self, texts: List[str]) -> Tuple[List[List[str]], np.ndarray]:
        """Run Non-Negative Matrix Factorization."""
        tfidf_vectorizer = TfidfVectorizer(stop_words='english', min_df=1)
        tfidf = tfidf_vectorizer.fit_transform(texts)
        feature_names = tfidf_vectorizer.get_feature_names_out()
        
        nmf = NMF(
            n_components=self.num_topics,
            random_state=42,
            init='nndsvd'
        )
        doc_topic_dist = nmf.fit_transform(tfidf)
        topics = self.extract_top_words(nmf, feature_names, self.top_n_words)
        return topics, doc_topic_dist

    def run_bertopic_fallback(self, texts: List[str], embeddings: np.ndarray) -> Tuple[List[List[str]], np.ndarray]:
        """
        Custom implementation reproducing the core mathematical steps of BERTopic:
        1. Embeddings (passed in)
        2. Semantic clustering via KMeans (instead of HDBSCAN for deterministic clusters)
        3. Class-based TF-IDF (c-TF-IDF) to extract topic representations
        """
        # 1. Clustering
        n_clusters = min(self.num_topics, len(texts))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(embeddings)
        
        # Calculate doc-topic distribution based on distances
        distances = kmeans.transform(embeddings)
        # Softmax over inverse distances
        inv_distances = 1.0 / (distances + 1e-8)
        doc_topic_dist = inv_distances / inv_distances.sum(axis=1, keepdims=True)
        
        # 2. c-TF-IDF: Join documents per cluster
        class_docs = {}
        for text, label in zip(texts, cluster_labels):
            class_docs[label] = class_docs.get(label, "") + " " + text
            
        cluster_corpus = [class_docs.get(i, "") for i in range(n_clusters)]
        
        # Apply standard TF-IDF on cluster corpus (which effectively matches c-TF-IDF)
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(cluster_corpus)
        feature_names = vectorizer.get_feature_names_out()
        
        topics = []
        for i in range(n_clusters):
            row = tfidf_matrix[i].toarray().flatten()
            top_word_indices = row.argsort()[:-self.top_n_words-1:-1]
            top_words = [feature_names[idx] for idx in top_word_indices if row[idx] > 0]
            # Pad if not enough words
            while len(top_words) < self.top_n_words:
                top_words.append("void")
            topics.append(top_words)
            
        return topics, doc_topic_dist

    def compute_coherence(self, topics: List[List[str]], texts: List[str]) -> float:
        """
        Compute topic coherence (simplified UMass metric).
        Measures the co-occurrence of top terms in the document corpus.
        """
        # Pre-process documents into word sets for quick lookup
        doc_words = [set(t.lower().split()) for t in texts]
        coherence_scores = []
        
        for topic in topics:
            score = 0.0
            for i in range(1, len(topic)):
                w_i = topic[i].lower()
                # Count docs containing w_i
                d_wi = sum(1 for d in doc_words if w_i in d)
                if d_wi == 0:
                    continue
                for j in range(i):
                    w_j = topic[j].lower()
                    # Count docs containing both w_i and w_j
                    d_wi_wj = sum(1 for d in doc_words if w_i in d and w_j in d)
                    score += math.log((d_wi_wj + 1) / d_wi)
            coherence_scores.append(score)
            
        return float(np.mean(coherence_scores))

    def compute_diversity(self, topics: List[List[str]]) -> float:
        """
        Compute topic diversity: proportion of unique words among top words of all topics.
        Value in [0, 1]. High diversity indicates less redundancy.
        """
        unique_words = set()
        total_words = 0
        for topic in topics:
            for word in topic:
                unique_words.add(word)
                total_words += 1
        if total_words == 0:
            return 0.0
        return len(unique_words) / total_words

    def compute_npmi(self, topics: List[List[str]], texts: List[str]) -> float:
        """
        Compute Normalized Pointwise Mutual Information (NPMI).
        Measures semantic relatedness of topic terms.
        """
        doc_words = [set(t.lower().split()) for t in texts]
        N = len(texts)
        if N == 0:
            return 0.0
            
        npmi_scores = []
        for topic in topics:
            topic_npmi = []
            for i in range(len(topic)):
                w_i = topic[i].lower()
                p_wi = sum(1 for d in doc_words if w_i in d) / N
                if p_wi == 0:
                    continue
                for j in range(i + 1, len(topic)):
                    w_j = topic[j].lower()
                    p_wj = sum(1 for d in doc_words if w_j in d) / N
                    if p_wj == 0:
                        continue
                    p_wi_wj = sum(1 for d in doc_words if w_i in d and w_j in d) / N
                    
                    if p_wi_wj > 0:
                        # PMI
                        pmi = math.log(p_wi_wj / (p_wi * p_wj))
                        # NPMI
                        npmi = pmi / (-math.log(p_wi_wj))
                        topic_npmi.append(npmi)
                    else:
                        topic_npmi.append(-1.0) # Maximum negative association (no co-occurrence)
            if topic_npmi:
                npmi_scores.append(np.mean(topic_npmi))
            else:
                npmi_scores.append(-1.0)
                
        return float(np.mean(npmi_scores))

if __name__ == "__main__":
    # Sample corpus
    corpus = [
        "Large Language Models (LLMs) are trained on massive textual datasets for text generation.",
        "Generative Adversarial Networks (GANs) formulate a game between generator and discriminator networks.",
        "Transformers utilize self-attention mechanisms to construct powerful sequence representations.",
        "Reinforcement Learning from Human Feedback (RLHF) aligns models to follow human preferences.",
        "Retrieval Augmented Generation (RAG) queries external indexes to generate grounded answers.",
        "Topic modeling algorithms like LDA and NMF discover latent thematic structures in text.",
        "Deep reinforcement learning agents learn optimal control policies from environmental rewards.",
        "Knowledge graphs organize semantic entities and relationships to improve search indexing."
    ]
    
    # 1. Preprocess & Get Embeddings
    comp = EmbeddingComparator()
    comp.mock_mode = True
    embeddings = comp.get_embeddings(corpus, "all-MiniLM-L6-v2")
    
    # 2. Run topic discovery comparison
    tc = TopicComparator(num_topics=3, top_n_words=5)
    
    # LDA
    lda_topics, lda_dist = tc.run_lda(corpus)
    lda_coh = tc.compute_coherence(lda_topics, corpus)
    lda_div = tc.compute_diversity(lda_topics)
    lda_npmi = tc.compute_npmi(lda_topics, corpus)
    
    # NMF
    nmf_topics, nmf_dist = tc.run_nmf(corpus)
    nmf_coh = tc.compute_coherence(nmf_topics, corpus)
    nmf_div = tc.compute_diversity(nmf_topics)
    nmf_npmi = tc.compute_npmi(nmf_topics, corpus)
    
    # BERTopic Fallback
    bt_topics, bt_dist = tc.run_bertopic_fallback(corpus, embeddings)
    bt_coh = tc.compute_coherence(bt_topics, corpus)
    bt_div = tc.compute_diversity(bt_topics)
    bt_npmi = tc.compute_npmi(bt_topics, corpus)
    
    print("--- TOPIC MODELING COMPARISONS ---")
    print(f"\n[LDA] Coherence: {lda_coh:.4f}, Diversity: {lda_div:.4f}, NPMI: {lda_npmi:.4f}")
    print(f" Topics: {lda_topics}")
    print(f"\n[NMF] Coherence: {nmf_coh:.4f}, Diversity: {nmf_div:.4f}, NPMI: {nmf_npmi:.4f}")
    print(f" Topics: {nmf_topics}")
    print(f"\n[BERTopic Fallback] Coherence: {bt_coh:.4f}, Diversity: {bt_div:.4f}, NPMI: {bt_npmi:.4f}")
    print(f" Topics: {bt_topics}")
