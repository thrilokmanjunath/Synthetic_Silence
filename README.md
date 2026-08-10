<div align="center">

# 🌌 Synthetic Silence
**An Explainable Multi-Agent Hallucination & Knowledge Void Detection Platform**

![Python](https://img.shields.io/badge/python-3.13+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3+-ee4c2c.svg)
![Status](https://img.shields.io/badge/Status-Functional_Research_Prototype-yellow.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

</div>

---

## The Problem
Large Language Models hallucinate by confidently bridging logical gaps where their underlying training data is sparse. They invent information in "Knowledge Voids." To deploy agents safely in research and scientific settings, we need mathematical guarantees on whether an LLM's claim is backed by the topological structure of human knowledge.

## What the System Does
Synthetic Silence mathematically discovers "silences"—the knowledge gaps and hallucinations that exist in LLM claims. 

It executes an asynchronous DAG multi-agent pipeline where a `PlannerAgent` routes a claim to a `ClaimIntelligenceAgent` (which decomposes it into falsifiable atomic claims) and an `EvidenceRetrievalAgent`. These claims are funneled into a mathematically authentic `TopicSAEEngine` that calculates reconstruction Mean Squared Error (MSE) and Sparsity to detect structural anomalies. Validated information voids are projected into a polymorphic SQL Knowledge Graph.

## Architecture

```mermaid
graph TD;
    User[User / Research Query] --> Planner[Planner Agent]
    Planner --> DAG[Async DAG Executor]
    DAG --> Claim[Claim Intelligence Agent]
    DAG --> Evid[Evidence Retrieval Agent]
    Claim --> SAE[TopicSAE / SilenceSAE]
    Evid --> SAE
    SAE --> UQ[Uncertainty Analysis]
    UQ --> KV[KnowledgeVoid Detection]
    KV --> DB[(Knowledge Graph / SQL)]
    DB --> Out[Research Output + Provenance]
```

## Key Capabilities

* ✅ **Multi-Agent DAG**: Asynchronous, concurrent multi-agent graph execution.
* ✅ **LLM Provider Abstraction**: Async support for Gemini and OpenAI with strict `mocked_test` execution safety.
* ✅ **TopicSAE Engine**: PyTorch Top-K Autoencoder to detect Information Voids from claim embeddings.
* ✅ **Polymorphic Knowledge Graph**: Tracks Concepts, Datasets, Methods, and Contradictions with full provenance via Alembic.
* ✅ **Uncertainty Quantification**: Expected Calibration Error (ECE), Predictive Entropy, and Brier Score bounds.
* 🛠 **Topological Data Analysis**: Uses Persistent Homology (via `gudhi`) to measure structural voids.
* 🧪 **Graph Autoencoder (GAE)**: Experimental structural network topology reconstruction.
* 🛠 **Semantic Embedding Generation**: Currently utilizes fallback mock tensors while dense retrieval integration is pending.

## Technology Stack

* **Machine Learning**: PyTorch, `gudhi`
* **Agent Orchestration**: `asyncio`, Pydantic
* **LLM Providers**: `google-genai`, `openai`
* **Database**: SQLAlchemy 2.0, Alembic, PostgreSQL/SQLite
* **Testing**: Pytest, `pytest-asyncio`

## Installation

```bash
git clone https://github.com/your-org/Synthetic_Silence.git
cd Synthetic_Silence
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

## Configuration

Duplicate the environment example to securely inject provider credentials:
```bash
cp .env.example .env
```
*(Ensure `GEMINI_API_KEY` or `OPENAI_API_KEY` are provided for live execution).*

## Execution Modes

Synthetic Silence securely handles provider abstraction using three strict execution modes configurable in `.env`:
- `live`: Performs real asynchronous HTTP requests to Gemini/OpenAI. Costs real credits.
- `mocked_test`: Intercepts generation calls and returns dynamically constructed Pydantic instances matching the requested agent schema. Used heavily in CI/CD. Requires no API keys.
- `offline_test`: Reverts to deterministic local models if present.

## Quick Start
*Note: A CLI/API wrapper is currently in development. Currently, workflows are tested directly through the DAG executor.*
```bash
uv run pytest tests/test_e2e.py -v
```

## Output and Artifacts
The system fundamentally revolves around tracking data provenance. Every asynchronous DAG run generates a strict `run_id`.
The Knowledge Graph projects:
- **Claims**: The LLM's atomic statements.
- **Evidence**: OpenAlex/ArXiv scraped text supporting or contradicting the claim.
- **KnowledgeVoids**: Database projections featuring Top-K Sparsity metrics and SAE Reconstruction Errors marking hallucinations.

## Testing
The repository contains 11 verified tests encompassing End-to-End interactions, Claim Extraction, Evidence Retrieval, and Top-K SAE Mathematics.
```bash
uv run pytest tests/
```

## Scientific Evaluation
- **Evaluated**: The internal mathematical limits of the TopicSAE constraint projection and LLM prompt schemas.
- **Not Evaluated**: Large-scale empirical validation on 10,000+ real-world TruthfulQA queries (Pending).

## Current Results
The system successfully traps contradictory evidence in an asynchronous loop, calculates reconstruction loss mathematically, and reliably routes safe and unsafe execution fallbacks across the DAG.

## Limitations
- **High Dependency Risk**: The graph projection relies on mock `torch.randn()` tensors representing semantic similarity. Native `SentenceTransformers` integration is required before this tool can be used scientifically.
- **Experimental Topology**: The `GraphAutoEncoder` is currently a stub.

## Project Status
**Functional Research Prototype**

## Repository Structure
```text
Synthetic_Silence/
├── core/
│   ├── llm/                      # Async Provider Abstraction
│   └── math/                     # Topology, Uncertainty, Graph Maths
├── database/                     # SQLAlchemy V3 Schema & Alembic
├── engines/
│   ├── agents/                   # DAG Executor and AI Agents
│   └── knowledge_void/           # TopicSAE PyTorch Engine
├── scripts/                      # DB Scaffolding and Legacy Runners
├── tests/                        # E2E Workflows and Unit Tests
└── README.md
```

## Future Roadmap
Review the `FUTURE_PLAN.md` file for strict developmental stabilization criteria, including semantic embedding integration, large-corpus validation, and eventual FastAPI API deployment.

## License
Distributed under the MIT License.
