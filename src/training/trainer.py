"""
Main training script for InfoVoid-GAN.

Implements the full training loop with:
- Alternating discriminator/generator updates
- Wandb logging
- Checkpointing
- Validation evaluation
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Optional
import wandb
import os
from tqdm import tqdm


class InfoVoidGANTrainer:
    """
    Trainer for the InfoVoid-GAN model.

    Uses separate optimizers for:
    - Discriminator (Adam, lr=1e-4)
    - Generator + Encoder + SAE + MINE (Adam, lr=1e-4)
    """

    def __init__(
        self,
        model,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        lr_d: float = 1e-4,
        lr_g: float = 1e-4,
        beta1: float = 0.5,
        beta2: float = 0.999,
        device: str = "cuda",
        checkpoint_dir: str = "./checkpoints",
        log_interval: int = 100,
        save_interval: int = 1000,
        use_wandb: bool = True,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.log_interval = log_interval
        self.save_interval = save_interval
        self.use_wandb = use_wandb

        os.makedirs(checkpoint_dir, exist_ok=True)

        # Separate optimizers for discriminator and generator
        self.optimizer_d = optim.Adam(
            self.model.discriminator.parameters(),
            lr=lr_d, betas=(beta1, beta2)
        )

        self.optimizer_g = optim.Adam(
            list(self.model.encoder.parameters()) +
            list(self.model.sae.parameters()) +
            list(self.model.mine.parameters()),
            lr=lr_g, betas=(beta1, beta2)
        )

        self.global_step = 0

        if use_wandb:
            wandb.init(project="synthetic-silence", name="infovoid-gan-v1")
            wandb.watch(self.model, log="all", log_freq=100)

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Single training step."""
        query_tokens = batch["query_tokens"].to(self.device)
        r_dense_tokens = batch["r_dense_tokens"].to(self.device)
        r_silent_tokens = batch["r_silent_tokens"].to(self.device)
        cdi_true = batch.get("cdi_true", None)
        if cdi_true is not None:
            cdi_true = cdi_true.to(self.device)

        # ====================
        # Update Discriminator
        # ====================
        self.optimizer_d.zero_grad()

        z_dense = self.model.encode(query_tokens, r_dense_tokens).detach()
        z_silent = self.model.encode(query_tokens, r_silent_tokens).detach()

        loss_d, _, gan_metrics = self.model.compute_gan_loss(z_dense, z_silent)
        loss_d.backward()
        self.optimizer_d.step()

        # ====================
        # Update Generator (Encoder + SAE + MINE)
        # ====================
        self.optimizer_g.zero_grad()

        total_loss, metrics = self.model.compute_total_loss(
            query_tokens, r_dense_tokens, r_silent_tokens, cdi_true
        )
        total_loss.backward()
        self.optimizer_g.step()

        # Combine metrics
        all_metrics = {**gan_metrics, **metrics}

        return all_metrics

    def validate(self) -> Dict[str, float]:
        """Run validation."""
        if self.val_loader is None:
            return {}

        self.model.eval()
        val_metrics = []

        with torch.no_grad():
            for batch in self.val_loader:
                query_tokens = batch["query_tokens"].to(self.device)
                r_tokens = batch["r_tokens"].to(self.device)

                outputs = self.model(query_tokens, r_tokens, return_components=False)
                val_metrics.append({
                    "silence_score": outputs["silence_score"].mean().item(),
                    "disc_prob": outputs["disc_prob"].mean().item(),
                    "nmi": outputs["nmi"].mean().item(),
                })

        # Average metrics
        avg_metrics = {}
        for key in val_metrics[0].keys():
            avg_metrics[f"val/{key}"] = sum(m[key] for m in val_metrics) / len(val_metrics)

        self.model.train()
        return avg_metrics

    def save_checkpoint(self, epoch: int):
        """Save model checkpoint."""
        path = os.path.join(self.checkpoint_dir, f"checkpoint_epoch_{epoch}.pt")
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_d_state_dict": self.optimizer_d.state_dict(),
            "optimizer_g_state_dict": self.optimizer_g.state_dict(),
            "global_step": self.global_step,
        }, path)
        print(f"Checkpoint saved: {path}")

    def train(self, num_epochs: int):
        """Main training loop."""
        self.model.train()

        for epoch in range(num_epochs):
            pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")

            for batch in pbar:
                metrics = self.train_step(batch)
                self.global_step += 1

                # Logging
                if self.global_step % self.log_interval == 0:
                    pbar.set_postfix({
                        "D_loss": f"{metrics['gan/d_loss']:.4f}",
                        "G_loss": f"{metrics['gan/g_loss']:.4f}",
                        "Silence": f"{metrics['sae_active_features']:.2f}",
                    })

                    if self.use_wandb:
                        wandb.log(metrics, step=self.global_step)

                # Checkpointing
                if self.global_step % self.save_interval == 0:
                    self.save_checkpoint(epoch)

            # Validation at end of epoch
            val_metrics = self.validate()
            if val_metrics and self.use_wandb:
                wandb.log(val_metrics, step=self.global_step)

            print(f"Epoch {epoch+1} complete. Val metrics: {val_metrics}")

        # Final save
        self.save_checkpoint(num_epochs)

        if self.use_wandb:
            wandb.finish()
