# Synthetic Silence — Project Overview & Implementation Workflow

This document summarizes the codebase, describes the components, and gives a step-by-step implementation and run guide for the Synthetic Silence project (InfoVoid-GAN).

**Repository Root**
- Code and resources: [README.md](README.md)
- Configuration: [configs/base.yaml](configs/base.yaml)
- Training entrypoint: [src/training/trainer.py](src/training/trainer.py)
- Models: [src/models](src/models)
- Metrics: [src/metrics](src/metrics)

**Core model files**
- InfoVoid-GAN: [src/models/infovoid_gan.py](src/models/infovoid_gan.py)
- Silence SAE: [src/models/silence_sae.py](src/models/silence_sae.py)
- MINE estimator: [src/models/mine_estimator.py](src/models/mine_estimator.py)

## High-level overview

InfoVoid-GAN integrates a latent encoder, a sparse autoencoder (Silence-SAE), a discriminator, and a mutual-information estimator (MINE). The training loop alternates between optimizing the discriminator (to detect silence) and the generator components (encoder + SAE + MINE) to produce informative encodings.

## Quick setup

1. Create and activate Python environment (Python >= 3.11).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

2. Edit `configs/base.yaml` for dataset paths, device, and logging.

3. Run training (examples):

```bash
# from repo root
python -m src.training.trainer --config configs/base.yaml
```

## Files & responsibilities

- `src/models/infovoid_gan.py`: orchestrates components. Implements `encode()`, `forward()`, GAN and total loss computations.
- `src/models/silence_sae.py`: TopK sparse autoencoder. Provides `encode()`, `decode()`, `forward()`, `compute_loss()` and analysis helpers.
- `src/models/mine_estimator.py`: MINE estimator providing `forward()`, `compute_loss()`, and `normalized_mi()`.
- `src/training/trainer.py`: training loop with two optimizers (`optimizer_d`, `optimizer_g`), batch handling, validation and checkpointing.
- `src/metrics/silence_score.py`: Silence score composition and other metrics like CDI and VVS.

## Step-by-step implementation checklist (what to confirm / finish)

1. Environment & dependencies
   - Confirm `requirements.txt` installs PyTorch 2.3+ and required packages (transformers, sentence-transformers, wandb, tqdm, numpy).

2. Data pipeline
   - Verify dataset class and `DataLoader` creation; ensure tokenization output keys match trainer expectations: `query_tokens`, `r_dense_tokens`, `r_silent_tokens`.
   - If missing, implement dataset in `src/data/` to yield those tensors.

3. Encoder
   - Implement `LatentEncoder.forward()` in [src/models/infovoid_gan.py](src/models/infovoid_gan.py).
     - If using a Hugging Face backbone in production, load `AutoModel` and pool outputs; otherwise, ensure the toy `nn.TransformerEncoder` receives pre-embedded token tensors.

4. Silence-SAE
   - Ensure `decode()`, `forward()`, `get_feature_sparsity()`, `get_silence_score_from_activations()`, and `compute_loss()` in [src/models/silence_sae.py](src/models/silence_sae.py) are implemented and tested. The SAE should:
     - Produce sparse activations via top-k or thresholding
     - Reconstruct latent `z` and provide a reconstruction loss
     - Return a sparsity penalty and a per-sample sparsity score used by the Silence Score metric

5. Discriminator
   - Implement `SilenceDiscriminator.forward()` in [src/models/infovoid_gan.py](src/models/infovoid_gan.py) to output a scalar logit or probability for each `z`.

6. MINE estimator
   - Confirm `normalized_mi()` implements entropy normalization (approximate H(X)) or accept external normalization signal.

7. Loss functions & training
   - Implement `compute_gan_loss()` and `compute_total_loss()` in `InfoVoidGAN` to return losses and metric dicts. Typical terms:
     - Discriminator BCE loss on real/dense vs silent latents
     - SAE reconstruction + sparsity penalties
     - MINE loss (negative MI) weighted by `mi_weight`
     - Optional CDI loss when ground-truth CDI provided

8. Trainer
   - In `src/training/trainer.py`:
     - Initialize `wandb` when `use_wandb` is true
     - Implement validation loop (`validate()`), checkpoint save (`save_checkpoint()`), and a `train()` method that iterates epochs and batches and calls `train_step()`
     - Add gradient clipping if configured

9. Metrics & evaluation
   - Implement or finish `CoverageDeficiencyIndex` and other metrics in [src/metrics/silence_score.py](src/metrics/silence_score.py)
   - Provide unit tests for `SilenceScore.__call__()` and `MINEEstimator.normalized_mi()`

10. Logging & checkpoints
    - Ensure `checkpoint_dir` from `configs/base.yaml` exists and checkpoints are saved with deterministic names.
    - Log metrics to WandB (or fallback to stdout + TensorBoard)

## Example training flow (concise)

1. Prepare dataset and tokenizers → create `DataLoader`
2. Instantiate model:

```python
from synthetic_silence.models import InfoVoidGAN
model = InfoVoidGAN(latent_dim=768, sae_features=16384, sae_topk=64)
```

3. Create trainer with `train_loader`, optional `val_loader`, and config values from `configs/base.yaml`.
4. Call `trainer.train(num_epochs)` which will:
   - For each batch: compute `z_dense` and `z_silent` via `encode()`
   - Update discriminator via `compute_gan_loss()`
   - Update generator components via `compute_total_loss()`
   - Periodically validate, log, and checkpoint

## Testing & validation suggestions

- Add small unit tests under `tests/` for:
  - SAE top-k sparsity behavior
  - MINE numerical stability on toy Gaussian data
  - Discriminator learning on synthetic dense vs silent latents
- Create a small synthetic dataset (few hundred samples) to run quick training/debug cycles.

## Recommended next steps

1. Implement the missing methods highlighted above and run a smoke test for one epoch.
2. Add CI with `pytest` and a sanity test that runs CPU-only for a short number of steps.
3. Add an example notebook or script that loads a checkpoint and runs `model.predict()` on a few query-response pairs.
4. Improve `README.md` with quick-start commands and checkpoint download instructions.

---

If you want, I can now:
- implement specific missing methods (point me at which file to start), or
- run a local smoke test (install dependencies and run one training step).

Created by the project assistant — let me know which next action you prefer.
