# Data Policy

To protect project hygiene, performance, and legal compliance, all researchers must adhere to this Data Policy.

## 1. Prohibited Commits (NEVER COMMIT)
- **Secrets/Credentials**: `.env`, API Keys, database passwords, or auth tokens.
- **Large Datasets**: Any dataset file (`.csv`, `.json`, `.sqlite`) larger than 50MB.
- **Machine Caches**: `.pytest_cache/`, `__pycache__/`, `.venv/`.
- **Private/Proprietary Data**: Do not commit datasets without open-source or academic distribution licenses.

## 2. Versioned Data
Only small, curated "sample" or "toy" datasets intended for unit testing or CI/CD validation may be committed to the `data/` or `research/datasets/` directories.

## 3. External Data Sources
When utilizing large external corpora (e.g., OpenAlex, TruthfulQA):
- The data should be fetched dynamically via scripts, OR
- The data should be downloaded locally to a path explicitly ignored by `.gitignore`.
- Provide a `download_data.sh` or Python fetching script to ensure the partner researcher can replicate the data environment.

## 4. Derived / Generated Data
Generated embeddings, intermediate tensors, or massive model weight files (`.pt`, `.safetensors`) must not be committed to the repository. Use `git-lfs` only if explicitly agreed upon for final artifact distribution.
