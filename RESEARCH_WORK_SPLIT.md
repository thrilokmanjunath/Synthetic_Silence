# Research Work Split

To maximize efficiency and avoid merge conflicts, we recommend dividing the upcoming technical implementations between the two researchers based on system architecture boundaries.

## Recommended Division of Labor

### RESEARCHER 1: Core Systems & Orchestration
**Focus:** The Multi-Agent DAG, APIs, and External Integrations.
**Upcoming Deliverables (Phase B):**
- Implement `OpenAlex` HTTPX asynchronous querying inside `EvidenceRetrievalAgent`.
- Ensure evidence schema maps cleanly to the `TopicSAEEngine`.
- Update E2E test suites in `tests/test_e2e.py` to handle the new OpenAlex mock dependencies.
- Explore FastAPI API endpoints (Phase D).

### RESEARCHER 2: Modeling & Mathematics
**Focus:** Mathematical modeling, topological analysis, and scientific evaluation.
**Upcoming Deliverables (Phase C & D):**
- Implement the Graph Convolutional Network (GCN) inside `core/math/graph.py` to replace the current `NotImplementedError` stub.
- Develop standard classification baselines inside `research/baselines/`.
- Design the `TruthfulQA` evaluation experiment script in `research/experiments/`.
- Analyze Top-K sparsity distributions and formulate the EVT dynamic threshold.

## Collaboration Interface
Both researchers will overlap at the `TopicSAEEngine` data boundary. Researcher 1 must ensure textual data is routed efficiently into the PyTorch engine, and Researcher 2 must ensure the PyTorch engine correctly calculates the structural topology of that data. 

**Review Requirement**: Researcher 1 must review Researcher 2's model implementations for computational efficiency. Researcher 2 must review Researcher 1's orchestration PRs to ensure the scientific data flow remains pristine.
