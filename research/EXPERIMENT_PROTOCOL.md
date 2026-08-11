# Experiment Protocol

To maintain scientific reproducibility, all research experiments must adhere to the following protocol.

## 1. Execution Contract
Every standalone experiment must be executed via a dedicated script in `research/experiments/` (e.g., `run_experiment_001.py`). Interactive notebooks (`.ipynb`) are for prototyping only and cannot serve as the final execution pathway for recorded results.

## 2. Mandatory Metadata Logging
Every executed experiment must log a structured JSON/YAML output to `research/results/` containing:
- **Experiment ID**: A unique, monotonic identifier (e.g., `EXP_001_TopicSAE_Validation`).
- **Timestamp**: Execution datetime in ISO 8601.
- **Git Commit SHA**: The exact commit hash of the repository during execution.
- **Random Seed**: If applicable, the seed used for deterministic data splitting or initialization.
- **Hyperparameters**: Dictionary of all configurations (e.g., epochs, learning rate, sparsity penalty).
- **Dataset Version**: The exact name, hash, or version tag of the input corpus.

## 3. Immutability of Results
Once an experiment is executed and its results are pushed to the repository (if small enough) or logged to a remote server, those results are considered immutable. Do not silently overwrite previous experiment output. Instead, increment the Experiment ID (e.g., `EXP_001b`) and re-run.
