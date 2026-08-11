# Research Methodology

The Synthetic Silence system evaluates the presence of "Knowledge Voids" — areas where retrieved semantic evidence contradicts, isolates, or fails to structurally support a generated claim.

## Methodological Phases

1.  **Data Ingestion**: Textual claims and associated evidence snippets are fetched via the `EvidenceRetrievalAgent`.
2.  **Representation Generation**: Text is projected into a dense semantic manifold using `SentenceTransformers` (`all-MiniLM-L6-v2`).
3.  **Topological Modeling (TopicSAE)**:
    *   A Sparse Autoencoder (`TopicSAE`) is trained on the semantic embeddings of the *evidence manifold*.
    *   The model attempts to learn the underlying feature distribution of the valid evidence.
4.  **Void Detection**:
    *   The claim's embedding is passed through the trained `TopicSAE`.
    *   The resulting **Reconstruction Mean Squared Error (MSE)** serves as the primary anomaly score.
    *   A high MSE indicates the claim exists outside the semantic support structure of the evidence (a Knowledge Void).

## Validation Baselines

Future implementations will validate this topological approach against standard density-based anomaly detectors, such as Isolation Forests, to prove the superior disentanglement of Top-K sparse activations.
