<div align="center">

# 🌌 Synthetic Silence
**An Explainable Multi-Agent Hallucination & Knowledge Void Detection Platform**

![Python](https://img.shields.io/badge/python-3.13+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3+-ee4c2c.svg)
![Status](https://img.shields.io/badge/Status-Functional_Research_Prototype-yellow.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

</div>

---

## 1. Project Title & Problem
**Synthetic Silence** mathematically discovers "silences"—the knowledge gaps and hallucinations that exist in LLM claims. Large Language Models hallucinate by confidently bridging logical gaps where their underlying training data is sparse. To deploy agents safely in scientific settings, we need mathematical guarantees on whether an LLM's claim is backed by the topological structure of human knowledge.

## 2. Motivation
By treating text not just as string sequences but as high-dimensional topological manifolds, we can train specialized Sparse Autoencoders (`TopicSAE`) on verified evidence to detect if a generated claim falls inside or outside the expected semantic boundaries. 

## 3. Current Status & Phase A0 Achievement
**Status**: `[COMPLETE]` — Phase A0 Baseline. 
The system operates a multi-agent DAG that accurately isolates semantic contradictions. Fallback mock tensors (`torch.randn`) have been entirely removed, and the pipeline securely integrates `sentence-transformers` for mathematically valid Top-K Sparsity reconstruction errors.

## 4. Current Architecture
Synthetic Silence uses an asynchronous DAG executor. A `PlannerAgent` routes queries to a `ClaimIntelligenceAgent` and `EvidenceRetrievalAgent`. Results are projected into a `TopicSAEEngine` that calculates reconstruction Mean Squared Error (MSE) to detect structural voids. Validated anomalies are stored in a polymorphic SQL Knowledge Graph.

## 5. Research-Modeling Pipeline
The repository is split into engineering infrastructure and a dedicated `research/` directory. All baseline comparisons, experiments, and scientific modeling scripts must adhere to the `research/EXPERIMENT_PROTOCOL.md` to ensure immutable, reproducible scientific provenance.

## 6. Installation & Second Device Setup
```bash
git clone https://github.com/thrilokmanjunath/Synthetic_Silence.git
cd Synthetic_Silence
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```
*(See `SECOND_DEVICE_SETUP.md` for specific multi-machine workflows).*

## 7. Running the Project & Tests
Duplicate `.env.example` to `.env` and supply keys for live execution.
```bash
uv run pytest tests/
```

## 8. Reproducing Experiments
Execute specific scripts in `research/experiments/` (e.g. `python research/experiments/run_experiment_001.py`). Results and metrics will be immutably stored in `research/results/` with Git commit SHAs attached.

## 9. Repository Structure
```text
Synthetic_Silence/
├── core/                         # Providers (LLM, Embeddings) and Math
├── database/                     # SQLAlchemy V3 Schema & Alembic
├── engines/                      # DAG Executor, AI Agents, and SAE
├── research/                     # Datasets, Experiments, Baselines, and Results
├── tests/                        # 100% Passing Unit & E2E Workflows
└── README.md
```

## 10. Collaboration Workflow
The project strictly operates on a branch-based peer-review system. `main` is the verified stable baseline. See `COLLABORATION.md` and `CONTRIBUTING.md` for details.

## 11. Current Limitations
`[NOT YET IMPLEMENTED]`
- The `GraphAutoencoder` (GAE) remains an unimplemented stub.
- The `EvidenceRetrievalAgent` currently generates stub evidence, pending `OpenAlex` integration.

## 12. Future Work (Research Roadmap)
- **Phase B**: OpenAlex Integration `[PLANNED]`
- **Phase C**: Graph Convolutional Network Integration `[PLANNED]`
*(See `FUTURE_PLAN.md` for detailed phasing).*
