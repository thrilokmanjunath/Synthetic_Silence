# FUTURE DEVELOPMENT PLAN

## Current Position
Synthetic Silence has successfully completed **Phase A0**. The asynchronous DAG executor is highly reliable, the PyTorch `TopicSAEEngine` utilizes authentic `sentence-transformers`, and the repository has been restructured into a reproducible research baseline.

---

## Roadmap

### PHASE A0: Verified Semantic Engine Baseline
**STATUS: [COMPLETE]**
- Removed mock tensor fallbacks (`torch.randn`).
- Implemented `SentenceTransformerProvider`.
- Verified Top-K sparsity math natively.

### PHASE A1: Research-Modeling/Reproducibility Foundation
**STATUS: [CURRENT]**
- Established the `research/` directory isolation.
- Implemented Git collaboration, code review, and experiment tracking protocols.

### PHASE B: OpenAlex Integration
**STATUS: [PLANNED]**
- Upgrade `EvidenceRetrievalAgent` to query `OpenAlex`, traverse citations, and fetch secondary abstract data dynamically.
- Replace current test stubs with HTTPX calls.

### PHASE C: Graph Convolutional Network (GCN) Integration
**STATUS: [PLANNED]**
- Complete the stub in `core/math/graph.py`.
- Implement a 2-layer Graph Convolutional Network (GCN) to calculate structural void topology over subgraph adjacency matrices.

### PHASE D: Experimentation and Evaluation
**STATUS: [PLANNED]**
- Run a large-scale corpus evaluation (e.g., TruthfulQA).
- Execute Ablation studies against standard baselines (e.g., Isolation Forest).

### PHASE E: Research Analysis and Visualization
**STATUS: [PLANNED]**
- Develop Python plotting scripts and potentially a React/Next.js dashboard to visually render the polymorphic Knowledge Graph.

### PHASE F: Final Research Validation
**STATUS: [PLANNED]**
- Review of topological bounds, calibration, and extreme value theory thresholds.

### PHASE G: Paper/Report Integration
**STATUS: [PLANNED]**
- Draft the final research findings into the `paper/` directory for publication.
