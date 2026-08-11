# Research Modeling Pipeline

This directory isolates the scientific modeling and empirical experimentation components of Synthetic Silence from the core production infrastructure.

## Structure

* **`baselines/`**: Reference implementations for standard evaluation (e.g., Isolation Forest, standard classification) against which `TopicSAE` is compared.
* **`configs/`**: YAML or JSON configurations defining experiment hyperparameters and data routing.
* **`datasets/`**: Input corpora. (Note: Only small sample sets should be versioned. Large sets remain external or `.gitignored`).
* **`evaluation/`**: Metrics, scoring functions, and topological validation logic.
* **`experiments/`**: Standalone, reproducible experiment scripts (`run_experiment_*.py`).
* **`models/`**: Serialization pathways, weights, and PyTorch mathematical models.
* **`results/`**: Output data, JSON metrics, and run artifacts from executed experiments.

## Policies

All research modeling must adhere to the [DATA POLICY](DATA_POLICY.md) and [EXPERIMENT PROTOCOL](EXPERIMENT_PROTOCOL.md) to maintain scientific rigor and reproducibility.
