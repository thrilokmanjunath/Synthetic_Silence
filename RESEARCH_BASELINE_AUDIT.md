# RESEARCH BASELINE AUDIT

## 1. Current Architecture
- **DAG Executor**: Multi-agent async executor mapping claims to evidence, analyzing semantic graphs, and evaluating voids.
- **Engines**: 
  - `TopicSAEEngine` (with fully integrated `sentence-transformers` for dense embeddings)
  - `EvidenceRetrievalAgent` (mocked OpenAlex, pending Phase B)
  - `ClaimIntelligenceAgent`
- **Data Layer**: SQLAlchemy with Alembic migrations, supporting `KnowledgeGraph` models (`Claim`, `Evidence`, `Void`).

## 2. Phase A0 Verification
- **Test Status**: `pytest` passes 100% (11/11 tests). Legacy `test_void_engine.py` was properly migrated with appropriate mocks.
- **Semantic Fallbacks**: All `torch.randn` fallbacks have been eliminated from production pathways. True dense embeddings are now used for `TopicSAE` reconstruction loss calculations. The only remaining `torch.randn` is explicitly used for experimental baseline generation in `evaluation/semantic_validation_experiment.py`.

## 3. Collaboration Readiness
- **Git State**: Local repository is functional, currently migrating branch name to `main`. Working tree has some uncommitted documentation updates and integration files from Phase A0.
- **Remote**: A git remote exists, but requires configuration confirmation.
- **Risks**: Currently lacks structured contribution policies (`CONTRIBUTING.md`), collaboration workflows, and an experiment protocol to prevent future regressions.

## 4. Recommended Next Steps
1. Commit the working tree and lock in the Phase A0 baseline.
2. Structure the `research/` directory.
3. Establish reproducibility and collaboration protocols.
4. Push to remote.
