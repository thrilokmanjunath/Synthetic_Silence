# FUTURE DEVELOPMENT PLAN

## Current Position
Synthetic Silence has successfully transitioned into a `Functional Research Prototype`. The core asynchronous DAG executor is highly reliable, the abstract LLM provider is functional, and the PyTorch `TopicSAEEngine` mathematics are sound. However, the system currently lacks true semantic embeddings (running on fallback mock tensors) and is unproven on a massive empirical corpus.

---

## Phase A — Critical Stabilization
**Objective:** Replace mock fallbacks with real computational dependencies to complete the pipeline.

**Priority:** P0 — Critical

1. **Semantic Embeddings Integration:**
   - *Problem:* `TopicSAEAgent` utilizes `torch.randn()` instead of calculating true semantic similarities.
   - *Implementation Plan:* Integrate `sentence-transformers` (e.g., `all-MiniLM-L6-v2`) natively into `engines/agents/topic_sae.py`.
   - *Success Criteria:* The `TopicSAEEngine` accepts actual encoded text arrays representing claims and retrieved evidence.

2. **Graph Autoencoder (GAE) Completion:**
   - *Problem:* `core/math/graph.py` contains a stub that raises `NotImplementedError`.
   - *Implementation Plan:* Implement a minimal 2-layer Graph Convolutional Network (GCN) to reconstruct subgraph adjacency matrices.
   - *Success Criteria:* A claim's structural void can be computed via true topological reconstruction error.

---

## Phase B — Scientific Validation
**Objective:** Prove the mathematical efficacy of SilenceSAE against real-world hallucinations.

**Priority:** P1 — High Priority

1. **Corpus Evaluation on TruthfulQA:**
   - *Plan:* Ingest the TruthfulQA dataset into the database and run the `DAGExecutor` across 1,000 queries.
   - *Outcome:* Measure how accurately the `KnowledgeVoid` detection isolates true hallucinations vs factual claims.

2. **Ablation Studies:**
   - *Plan:* Compare TopicSAE's reconstruction anomaly scores against traditional `IsolationForest` baselines to definitively prove the superiority of Top-K Sparsity in high-dimensional text.

---

## Phase C — Intelligence Improvements
**Objective:** Enhance the multi-agent reasoning capabilities.

**Priority:** P2 — Important

1. **Multi-hop Evidence Reasoning:**
   - *Plan:* Upgrade `EvidenceRetrievalAgent` to query `OpenAlex`, traverse citations, and fetch secondary abstract data if the primary search returns low confidence.
2. **Adaptive TopicSAE Thresholds:**
   - *Plan:* Replace hardcoded MSE boundary checks (`< 0.05`) with statistically-calibrated dynamic thresholds using Extreme Value Theory (EVT).

---

## Phase D — Scalability & Production Hardening
**Objective:** Deploy Synthetic Silence as an enterprise Research Platform API.

**Priority:** P3 — Future Enhancement

1. **FastAPI Endpoints:**
   - *Plan:* Wrap the `DAGExecutor` into a production-grade FastAPI server offering websockets for real-time agent execution streaming.
2. **Vector Database Integration:**
   - *Plan:* Replace local SQLAlchemy with `pgvector` or `Pinecone` for low-latency dense semantic retrieval.
3. **Frontend Dashboard:**
   - *Plan:* Develop a React/Next.js dashboard to visually render the polymorphic Knowledge Graph and discovered Knowledge Voids interactively.
