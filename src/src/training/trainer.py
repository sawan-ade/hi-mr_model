"""
training/trainer.py
===================
Unified training loop for Seq2Seq and Transformer models.

Features
--------
- Mixed precision (AMP fp16) via torch.cuda.amp
- Gradient accumulation (effective large batch on small GPU)
- Checkpoint save / auto-resume
- Best model tracking (by validation BLEU)
- Early stopping
- Scheduled teacher forcing annealing
- CSV + JSON metric logging
- tqdm progress bars
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm


# ──────────────────────────────────────────────────────────────────────────────
# Training state (survives checkpoint save/load)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainingState:
    """Minimal state that must be saved to fully resume interrupted training."""
    epoch:           int   = 0
    global_step:     int   = 0
    best_bleu:       float = 0.0
    best_loss:       float = float("inf")
    patience_count:  int   = 0
    train_losses:    List[float] = field(default_factory=list)
    val_losses:      List[float] = field(default_factory=list)
    train_bleus:     List[float] = field(default_factory=list)
    val_bleus:       List[float] = field(default_factory=list)
    train_chrfs:     List[float] = field(default_factory=list)
    val_chrfs:       List[float] = field(default_factory=list)


# ──────────────────────────────────────────────────────────────────────────────
# Seq2Seq Trainer
# ──────────────────────────────────────────────────────────────────────────────

class Seq2SeqTrainer:
    """
    Training engine for the LSTM Seq2Seq model (Part I of the assignment).

    Design decisions
    ----------------
    AMP (fp16)
    ----------
    torch.cuda.amp.autocast() wraps the forward pass with automatic casting
    of eligible ops to float16.  GradScaler prevents underflow in fp16 gradients
    by multiplying the loss by a large scale factor, then unscaling before
    the optimizer.update step.  On a T4 GPU, AMP gives ~1.5-2× speedup.

    Gradient accumulation
    ---------------------
    With batch_size=64 and grad_accum_steps=4, effective batch size = 256.
    We call optimizer.step() only every `grad_accum_steps` forward passes.
    Loss is divided by grad_accum_steps before backward to keep gradient
    magnitudes consistent with a true batch of 256.

    Teacher forcing schedule
    -------------------------
    Linear decay from initial_tf_ratio to final_tf_ratio over num_epochs.
    epoch 0   : tf = initial (1.0) — fast convergence on ground truth
    epoch N   : tf = final   (0.3) — model uses own predictions
    This addresses exposure bias gradually rather than abruptly.

    Checkpoint resume
    -----------------
    Save both model + optimizer + scaler + TrainingState to a single .pt file.
    On resume: load all of these; training continues from exact same step.
    """

    def __init__(
        self,
        model:              nn.Module,
        train_loader:       DataLoader,
        val_loader:         DataLoader,
        checkpoint_dir:     str,
        log_dir:            str,
        device:             torch.device,
        lr:                 float = 3e-4,
        weight_decay:       float = 1e-5,
        num_epochs:         int   = 30,
        warmup_steps:       int   = 1000,
        grad_clip:          float = 1.0,
        grad_accum_steps:   int   = 1,
        fp16:               bool  = True,
        label_smoothing:    float = 0.1,
        pad_idx:            int   = 0,
        patience:           int   = 7,
        initial_tf_ratio:   float = 1.0,
        final_tf_ratio:     float = 0.3,
        eval_fn:            Optional[Callable] = None,  # fn(model, val_loader) → {bleu, chrf}
        experiment_name:    str   = "seq2seq",
    ) -> None:
        self.model           = model
        self.train_loader    = train_loader
        self.val_loader      = val_loader
        self.checkpoint_dir  = checkpoint_dir
        self.log_dir         = log_dir
        self.device          = device
        self.num_epochs      = num_epochs
        self.grad_clip       = grad_clip
        self.grad_accum_steps = grad_accum_steps
        self.fp16            = fp16 and device.type == "cuda"
        self.patience        = patience
        self.initial_tf_ratio = initial_tf_ratio
        self.final_tf_ratio  = final_tf_ratio
        self.eval_fn         = eval_fn
        self.experiment_name = experiment_name

        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        # ── Loss function ─────────────────────────────────────────────────────
        # Label smoothing: instead of hard 0/1 targets, use (1-ε) for correct
        # and ε/(V-1) for all others.  Reduces over-confidence, improves BLEU.
        self.criterion = nn.CrossEntropyLoss(
            ignore_index=pad_idx,
            label_smoothing=label_smoothing,
        )

        # ── Optimiser ─────────────────────────────────────────────────────────
        # AdamW: Adam with decoupled weight decay (Loshchilov & Hutter, 2019).
        # Decoupled WD applies regularisation uniformly to all parameters,
        # unlike L2 regularisation which interacts with Adam's adaptive LR.
        self.optimizer = AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.98),   # β2=0.98 recommended for Transformer/LSTM MT
            eps=1e-9,
        )

        # ── Scheduler: linear warmup → cosine decay ───────────────────────────
        total_steps = num_epochs * len(train_loader) // grad_accum_steps
        warmup_sched = LinearLR(
            self.optimizer,
            start_factor=0.01,   # Start at 1% of peak LR
            total_iters=warmup_steps,
        )
        cosine_sched = CosineAnnealingLR(
            self.optimizer,
            T_max=max(total_steps - warmup_steps, 1),
            eta_min=lr * 0.01,   # Min LR = 1% of peak
        )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_sched, cosine_sched],
            milestones=[warmup_steps],
        )

        # ── AMP scaler ────────────────────────────────────────────────────────
        # GradScaler manages the loss scale to prevent fp16 underflow.
        # init_scale=2**16 is the default starting scale factor.
        self.scaler = GradScaler(enabled=self.fp16)

        # Training state (survives checkpoint)
        self.state = TrainingState()

    # ──────────────────────────────────────────────────────────────────────────

    def _get_tf_ratio(self, epoch: int) -> float:
        """Linear teacher forcing decay."""
        progress = epoch / max(self.num_epochs - 1, 1)
        return self.initial_tf_ratio - progress * (self.initial_tf_ratio - self.final_tf_ratio)

    def _save_checkpoint(self, name: str) -> None:
        """Save full training state to disk."""
        path = os.path.join(self.checkpoint_dir, f"{self.experiment_name}_{name}.pt")
        torch.save({
            "model_state":     self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "scaler_state":    self.scaler.state_dict(),
            "training_state":  self.state.__dict__,
        }, path)
        print(f"  Saved checkpoint: {path}")

    def load_checkpoint(self, path: str) -> None:
        """Resume training from a checkpoint."""
        print(f"Loading checkpoint: {path}")
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.scheduler.load_state_dict(ckpt["scheduler_state"])
        self.scaler.load_state_dict(ckpt["scaler_state"])
        for k, v in ckpt["training_state"].items():
            setattr(self.state, k, v)
        print(f"  Resumed from epoch {self.state.epoch}, step {self.state.global_step}")

    def _try_auto_resume(self) -> None:
        """Auto-resume if a 'latest' checkpoint exists."""
        latest = os.path.join(
            self.checkpoint_dir, f"{self.experiment_name}_latest.pt"
        )
        if os.path.exists(latest):
            print("Found latest checkpoint — auto-resuming.")
            self.load_checkpoint(latest)

    # ──────────────────────────────────────────────────────────────────────────

    def train_epoch(self, epoch: int) -> float:
        """Run one training epoch. Returns average loss."""
        self.model.train()
        total_loss = 0.0
        n_batches  = 0
        tf_ratio   = self._get_tf_ratio(epoch)

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1} [train]", leave=False)
        self.optimizer.zero_grad()

        for step, batch in enumerate(pbar):
            # Unpack batch — exact format depends on your Dataset class
            src, src_len, tgt, tgt_len = [b.to(self.device) for b in batch[:4]] if len(batch) == 4 \
                else (batch["src"].to(self.device), batch["src_len"].to(self.device),
                      batch["tgt"].to(self.device), batch["tgt_len"].to(self.device))

            # ── Forward pass under AMP ────────────────────────────────────────
            with autocast(enabled=self.fp16):
                logits, _ = self.model(
                    src, src_len, tgt,
                    teacher_forcing_ratio=tf_ratio,
                )
                # logits: (batch, tgt_len-1, vocab_size)
                # tgt[:, 1:]: (batch, tgt_len-1) — shift by 1 to predict next token
                B, T, V = logits.shape
                loss = self.criterion(
                    logits.reshape(B * T, V),
                    tgt[:, 1:].reshape(B * T),
                )
                # Divide by grad_accum_steps so gradients have correct scale
                loss = loss / self.grad_accum_steps

            # ── Backward ──────────────────────────────────────────────────────
            self.scaler.scale(loss).backward()

            if (step + 1) % self.grad_accum_steps == 0:
                # Unscale before clip (required by AMP)
                self.scaler.unscale_(self.optimizer)
                # Gradient clipping: prevents LSTM gradient explosion
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()
                self.optimizer.zero_grad()
                self.state.global_step += 1

            actual_loss = loss.item() * self.grad_accum_steps
            total_loss += actual_loss
            n_batches  += 1
            pbar.set_postfix(
                loss=f"{actual_loss:.4f}",
                tf=f"{tf_ratio:.2f}",
                lr=f"{self.scheduler.get_last_lr()[0]:.2e}",
            )

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def eval_epoch(self, loader: DataLoader) -> float:
        """Run validation. Returns average loss."""
        self.model.eval()
        total_loss = 0.0
        n_batches  = 0

        for batch in tqdm(loader, desc="Eval", leave=False):
            src, src_len, tgt, tgt_len = [b.to(self.device) for b in batch[:4]] if len(batch) == 4 \
                else (batch["src"].to(self.device), batch["src_len"].to(self.device),
                      batch["tgt"].to(self.device), batch["tgt_len"].to(self.device))

            with autocast(enabled=self.fp16):
                logits, _ = self.model(src, src_len, tgt, teacher_forcing_ratio=0.0)
                B, T, V = logits.shape
                loss = self.criterion(
                    logits.reshape(B * T, V),
                    tgt[:, 1:].reshape(B * T),
                )

            total_loss += loss.item()
            n_batches  += 1

        return total_loss / max(n_batches, 1)

    # ──────────────────────────────────────────────────────────────────────────

    def train(self) -> TrainingState:
        """
        Main training loop.

        Flow per epoch:
          1. Train one epoch → train_loss
          2. Validate loss → val_loss
          3. Compute BLEU/CHRF via eval_fn (optional, slower)
          4. Save 'latest' checkpoint (for auto-resume)
          5. Save 'best' checkpoint if val_bleu improved
          6. Early stopping check
          7. Log metrics to CSV + JSON
        """
        self._try_auto_resume()
        start_epoch = self.state.epoch

        print(f"\n{'='*60}")
        print(f"  Starting training: {self.experiment_name}")
        print(f"  Epochs: {start_epoch} → {self.num_epochs}")
        print(f"  Device: {self.device}  |  fp16: {self.fp16}")
        print(f"  Model params: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
        print(f"{'='*60}\n")

        for epoch in range(start_epoch, self.num_epochs):
            t0 = time.time()
            self.state.epoch = epoch

            # ── Train ─────────────────────────────────────────────────────────
            train_loss = self.train_epoch(epoch)

            # ── Validate loss ─────────────────────────────────────────────────
            val_loss = self.eval_epoch(self.val_loader)

            # ── Compute MT metrics ────────────────────────────────────────────
            train_bleu = train_chrf = val_bleu = val_chrf = 0.0
            if self.eval_fn is not None:
                metrics = self.eval_fn(self.model, self.val_loader)
                val_bleu  = metrics.get("bleu",  0.0)
                val_chrf  = metrics.get("chrf",  0.0)
                train_metrics = self.eval_fn(self.model, self.train_loader, max_batches=50)
                train_bleu = train_metrics.get("bleu", 0.0)
                train_chrf = train_metrics.get("chrf", 0.0)

            elapsed = time.time() - t0

            # ── Log ───────────────────────────────────────────────────────────
            self.state.train_losses.append(train_loss)
            self.state.val_losses.append(val_loss)
            self.state.train_bleus.append(train_bleu)
            self.state.val_bleus.append(val_bleu)
            self.state.train_chrfs.append(train_chrf)
            self.state.val_chrfs.append(val_chrf)
            self._log_metrics(epoch)

            print(
                f"Epoch {epoch+1:03d}/{self.num_epochs} | "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
                f"val_BLEU={val_bleu:.2f} val_CHRF={val_chrf:.2f} | "
                f"{elapsed:.1f}s"
            )

            # ── Checkpoint ───────────────────────────────────────────────────
            self._save_checkpoint("latest")

            if val_bleu > self.state.best_bleu:
                self.state.best_bleu = val_bleu
                self.state.patience_count = 0
                self._save_checkpoint("best")
                print(f"  ★ New best BLEU: {val_bleu:.2f}")
            elif val_loss < self.state.best_loss:
                self.state.best_loss = val_loss
                self.state.patience_count = 0
                if self.eval_fn is None:
                    self._save_checkpoint("best")
            else:
                self.state.patience_count += 1
                if self.state.patience_count >= self.patience:
                    print(f"\nEarly stopping at epoch {epoch+1} (patience={self.patience})")
                    break

        print(f"\nTraining complete. Best BLEU: {self.state.best_bleu:.2f}")
        return self.state

    def _log_metrics(self, epoch: int) -> None:
        """Append metrics to CSV and write full JSON."""
        csv_path  = os.path.join(self.log_dir, f"{self.experiment_name}_metrics.csv")
        json_path = os.path.join(self.log_dir, f"{self.experiment_name}_metrics.json")

        # CSV: append one row per epoch
        write_header = not os.path.exists(csv_path)
        with open(csv_path, "a") as f:
            if write_header:
                f.write("epoch,train_loss,val_loss,train_bleu,val_bleu,train_chrf,val_chrf\n")
            f.write(
                f"{epoch+1},"
                f"{self.state.train_losses[-1]:.6f},"
                f"{self.state.val_losses[-1]:.6f},"
                f"{self.state.train_bleus[-1]:.4f},"
                f"{self.state.val_bleus[-1]:.4f},"
                f"{self.state.train_chrfs[-1]:.4f},"
                f"{self.state.val_chrfs[-1]:.4f}\n"
            )

        # JSON: full state (overwrites each epoch)
        with open(json_path, "w") as f:
            json.dump(self.state.__dict__, f, indent=2)


# ──────────────────────────────────────────────────────────────────────────────
# Language Model Trainer (for BERT / GPT pretraining)
# ──────────────────────────────────────────────────────────────────────────────

class LMTrainer:
    """
    Pretraining loop for BERT (MLM) and GPT (CLM) models.

    Similar to Seq2SeqTrainer but:
    - Loss comes from model.forward() directly (model returns 'loss' key)
    - No teacher forcing
    - Larger grad_accum_steps for effective large batch
    - Cosine decay with warmup (standard for LM pretraining)
    """

    def __init__(
        self,
        model:             nn.Module,
        train_loader:      DataLoader,
        val_loader:        DataLoader,
        checkpoint_dir:    str,
        log_dir:           str,
        device:            torch.device,
        lr:                float = 6e-4,
        weight_decay:      float = 0.1,
        num_epochs:        int   = 10,
        warmup_steps:      int   = 2000,
        grad_clip:         float = 1.0,
        grad_accum_steps:  int   = 4,
        fp16:              bool  = True,
        experiment_name:   str   = "lm_pretrain",
    ) -> None:
        self.model           = model
        self.train_loader    = train_loader
        self.val_loader      = val_loader
        self.checkpoint_dir  = checkpoint_dir
        self.log_dir         = log_dir
        self.device          = device
        self.num_epochs      = num_epochs
        self.grad_clip       = grad_clip
        self.grad_accum_steps = grad_accum_steps
        self.fp16            = fp16 and device.type == "cuda"
        self.experiment_name = experiment_name

        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        # ── Optimiser ─────────────────────────────────────────────────────────
        # Separate weight decay: do not apply to biases or norms (standard practice)
        decay_params     = [p for n, p in model.named_parameters()
                            if p.requires_grad and "bias" not in n and "norm" not in n]
        no_decay_params  = [p for n, p in model.named_parameters()
                            if p.requires_grad and ("bias" in n or "norm" in n)]
        self.optimizer = AdamW(
            [
                {"params": decay_params,    "weight_decay": weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=(0.9, 0.95),  # β2=0.95 for large-batch LM training (GPT-3 setting)
        )

        total_steps  = num_epochs * len(train_loader) // grad_accum_steps
        warmup_sched = LinearLR(self.optimizer, start_factor=0.01, total_iters=warmup_steps)
        cosine_sched = CosineAnnealingLR(
            self.optimizer, T_max=max(total_steps - warmup_steps, 1), eta_min=lr * 0.01
        )
        self.scheduler = SequentialLR(
            self.optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_steps]
        )
        self.scaler = GradScaler(enabled=self.fp16)
        self.state  = TrainingState()

    def _save_checkpoint(self, name: str) -> None:
        path = os.path.join(self.checkpoint_dir, f"{self.experiment_name}_{name}.pt")
        torch.save({
            "model_state":     self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "scaler_state":    self.scaler.state_dict(),
            "training_state":  self.state.__dict__,
        }, path)

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.scheduler.load_state_dict(ckpt["scheduler_state"])
        self.scaler.load_state_dict(ckpt["scaler_state"])
        for k, v in ckpt["training_state"].items():
            setattr(self.state, k, v)

    def train(self) -> TrainingState:
        """Main LM pretraining loop."""
        latest = os.path.join(self.checkpoint_dir, f"{self.experiment_name}_latest.pt")
        if os.path.exists(latest):
            print(f"Auto-resuming from {latest}")
            self.load_checkpoint(latest)

        for epoch in range(self.state.epoch, self.num_epochs):
            self.state.epoch = epoch
            self.model.train()
            total_loss = 0.0
            n_batches  = 0
            self.optimizer.zero_grad()

            pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1} [pretrain]", leave=False)

            for step, batch in enumerate(pbar):
                # batch is a dict with at least 'input_ids' and optionally 'labels'
                batch = {k: v.to(self.device) for k, v in batch.items()}

                with autocast(enabled=self.fp16):
                    out  = self.model(**batch)
                    loss = out["loss"] / self.grad_accum_steps

                self.scaler.scale(loss).backward()

                if (step + 1) % self.grad_accum_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    self.state.global_step += 1

                actual = loss.item() * self.grad_accum_steps
                total_loss += actual
                n_batches  += 1
                pbar.set_postfix(loss=f"{actual:.4f}", ppl=f"{2**actual:.1f}")

            avg_loss = total_loss / max(n_batches, 1)
            self.state.train_losses.append(avg_loss)

            # Validation
            val_loss = self._eval()
            self.state.val_losses.append(val_loss)

            print(f"Epoch {epoch+1} | train_loss={avg_loss:.4f}  val_loss={val_loss:.4f}  "
                  f"train_ppl={2**avg_loss:.2f}  val_ppl={2**val_loss:.2f}")

            self._save_checkpoint("latest")
            if val_loss < self.state.best_loss:
                self.state.best_loss = val_loss
                self._save_checkpoint("best")

        return self.state

    @torch.no_grad()
    def _eval(self) -> float:
        self.model.eval()
        total = n = 0.0
        for batch in tqdm(self.val_loader, desc="Val", leave=False):
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with autocast(enabled=self.fp16):
                out  = self.model(**batch)
                loss = out["loss"]
            total += loss.item()
            n     += 1
        return total / max(n, 1)
