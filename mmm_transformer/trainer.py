"""MMMTrainer — adversarial training for the Causal Transformer MMM.

Training procedure (Sec. 4.3 of CT paper, adapted for continuous spend):

  Each step:
    Step A — Update θ_A (G_A parameters only):
      Freeze representation encoder; compute L_GA = MSE(GA(Φ_det), a_norm).
      G_A learns to extract spend information from the *detached* representation.

    Step B — Update θ_R, θ_Y (encoder + G_Y):
      Forward pass with grad. Compute:
        L_GY   = factual MSE loss (predict Y_{t+1} from Φ_t + spend_t)
        L_conf = α × MSE(GA(Φ), 0.5)  [adversarial: Φ_t pushed to be spend-uninformative]
        L_prior = MAP prior (optional, every N steps)
      Minimise L_GY + L_conf + λ_prior × L_prior.

  EMA:
    After every step, update EMA model parameters (Eq. 20 of CT paper).
    EMA model is used for evaluation and ATE computation.

  Separate AdamW optimisers for θ_A and (θ_R, θ_Y) allow independent learning rates
  and weight decay — important for adversarial stability.
"""

import copy
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from .config import MMMConfig
from .model import CausalTransformerMMM
from .losses import MAPPriorLoss, cdc_loss_continuous, factual_outcome_loss
from .data import MMMDataset, make_dataloader


# ── EMA wrapper ───────────────────────────────────────────────────────────────

class EMAModel:
    """Exponential Moving Average of model parameters (Eq. 20 in CT paper).

    Used to smooth the adversarial training dynamics and produce a stable
    model for evaluation and ATE estimation.
    θ_EMA ← β × θ_EMA + (1 − β) × θ
    """

    def __init__(self, model: nn.Module, beta: float = 0.999):
        self.beta = beta
        self.ema = copy.deepcopy(model)
        self.ema.eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        for ema_p, p in zip(self.ema.parameters(), model.parameters()):
            ema_p.data.mul_(self.beta).add_(p.data, alpha=1.0 - self.beta)

    @property
    def model(self) -> nn.Module:
        return self.ema


# ── Trainer ───────────────────────────────────────────────────────────────────

class MMMTrainer:
    """Trains CausalTransformerMMM with adversarial CDC loss and optional MAP prior."""

    def __init__(
        self,
        model: CausalTransformerMMM,
        config: MMMConfig,
        device: str = 'cpu',
    ):
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.ema = EMAModel(model, beta=config.ema_beta)

        self.prior_loss: Optional[MAPPriorLoss] = (
            MAPPriorLoss(config).to(device) if config.use_map_prior else None
        )

        # ── Separate parameter groups for adversarial optimisation ───────────
        ga_ids = {id(p) for p in model.G_A.parameters()}
        main_params = [p for p in model.parameters() if id(p) not in ga_ids]
        ga_params   = list(model.G_A.parameters())

        self.opt_main = AdamW(main_params, lr=config.lr, weight_decay=config.weight_decay)
        self.opt_adv  = AdamW(ga_params,   lr=config.lr, weight_decay=config.weight_decay)

        self.global_step = 0
        self.history: Dict[str, List[float]] = {
            'train_loss': [], 'val_loss': [],
            'L_GY': [], 'L_conf': [], 'L_GA': [], 'L_prior': [],
        }

    # ── Batch helpers ─────────────────────────────────────────────────────────

    def _to_device(self, batch: Dict[str, torch.Tensor]):
        return {k: v.to(self.device) for k, v in batch.items()}

    def _get_creatives(self, dataset: MMMDataset):
        text = dataset.text_emb.to(self.device) if dataset.text_emb is not None else None
        img  = dataset.img_emb.to(self.device)  if dataset.img_emb  is not None else None
        return text, img

    # ── Single training step ──────────────────────────────────────────────────

    def _train_step(
        self,
        batch: Dict[str, torch.Tensor],
        text_emb: Optional[torch.Tensor],
        img_emb: Optional[torch.Tensor],
    ) -> Dict[str, float]:
        self.model.train()
        b = self._to_device(batch)
        spend    = b['spend']       # [B, T, K]
        controls = b['controls']    # [B, T, C]
        outcomes = b['outcomes']    # [B, T, n_y]
        static   = b.get('static')  # [B, S] or None

        # ── Step A: update G_A (θ_A) — adversarial head learns to predict spend ──
        self.opt_adv.zero_grad()
        with torch.no_grad():
            repr_det = self.model(spend, controls, outcomes, static, text_emb, img_emb)['repr']
        a_pred_adv = self.model.G_A(repr_det)
        L_GA = cdc_loss_continuous(a_pred_adv, spend, self.config.alpha)['L_GA']
        L_GA.backward()
        nn.utils.clip_grad_norm_(list(self.model.G_A.parameters()), self.config.grad_clip)
        self.opt_adv.step()

        # ── Step B: update θ_R, θ_Y — encoder + outcome head ─────────────────
        self.opt_main.zero_grad()

        # Attach grad to spend if MAP sign prior is active this step
        need_spend_grad = (
            self.config.use_map_prior
            and self.prior_loss is not None
            and self.global_step % self.config.map_prior_every_n_steps == 0
        )
        if need_spend_grad:
            spend = spend.detach().requires_grad_(True)

        out    = self.model(spend, controls, outcomes, static, text_emb, img_emb)
        y_pred = out['y_pred']
        a_pred = out['a_pred']

        L_GY   = factual_outcome_loss(y_pred, outcomes)
        L_conf = cdc_loss_continuous(a_pred, spend.detach(), self.config.alpha)['L_conf']
        total  = L_GY + L_conf

        L_prior_val = 0.0
        if need_spend_grad and self.prior_loss is not None:
            L_prior = self.prior_loss.sign_loss(y_pred, spend)
            total   = total + self.config.map_prior_weight * L_prior
            L_prior_val = L_prior.item()

        total.backward()

        # Clip gradients for main parameter group (exclude G_A params)
        ga_ids = {id(p) for p in self.model.G_A.parameters()}
        main_grads = [p for p in self.model.parameters()
                      if id(p) not in ga_ids and p.grad is not None]
        nn.utils.clip_grad_norm_(main_grads, self.config.grad_clip)
        self.opt_main.step()

        # EMA update
        self.ema.update(self.model)
        self.global_step += 1

        return {
            'loss':    total.item(),
            'L_GY':   L_GY.item(),
            'L_conf': L_conf.item(),
            'L_GA':   L_GA.item(),
            'L_prior': L_prior_val,
        }

    # ── Validation step (runs on EMA model) ───────────────────────────────────

    @torch.no_grad()
    def _val_step(
        self,
        batch: Dict[str, torch.Tensor],
        text_emb: Optional[torch.Tensor],
        img_emb: Optional[torch.Tensor],
    ) -> float:
        self.ema.model.eval()
        b = self._to_device(batch)
        out = self.ema.model(
            b['spend'], b['controls'], b['outcomes'],
            b.get('static'), text_emb, img_emb,
        )
        return factual_outcome_loss(out['y_pred'], b['outcomes']).item()

    # ── Full training loop ────────────────────────────────────────────────────

    def fit(
        self,
        train_dataset: MMMDataset,
        val_dataset: Optional[MMMDataset] = None,
        n_epochs: int = 200,
        verbose: bool = True,
        log_every: int = 10,
    ) -> Dict[str, List[float]]:
        """Train the model for n_epochs.  Returns training history dict."""
        train_loader = make_dataloader(train_dataset, self.config.batch_size, shuffle=True)
        val_loader   = (
            make_dataloader(val_dataset, self.config.batch_size, shuffle=False)
            if val_dataset else None
        )
        text_emb, img_emb = self._get_creatives(train_dataset)

        scheduler = CosineAnnealingLR(self.opt_main, T_max=n_epochs)

        for epoch in range(n_epochs):
            # ── Training ───────────────────────────────────────────────────
            step_metrics: Dict[str, List[float]] = {
                k: [] for k in ['loss', 'L_GY', 'L_conf', 'L_GA', 'L_prior']
            }
            for batch in train_loader:
                m = self._train_step(batch, text_emb, img_emb)
                for k in step_metrics:
                    step_metrics[k].append(m[k])

            def mean(lst):
                return sum(lst) / max(len(lst), 1)

            epoch_loss = mean(step_metrics['loss'])
            self.history['train_loss'].append(epoch_loss)
            for k in ['L_GY', 'L_conf', 'L_GA', 'L_prior']:
                self.history[k].append(mean(step_metrics[k]))

            # ── Validation ─────────────────────────────────────────────────
            val_loss: Optional[float] = None
            if val_loader:
                val_text, val_img = self._get_creatives(val_dataset)
                val_losses = [self._val_step(b, val_text, val_img) for b in val_loader]
                val_loss = mean(val_losses)
                self.history['val_loss'].append(val_loss)

            scheduler.step()

            if verbose and (epoch % log_every == 0 or epoch == n_epochs - 1):
                val_str = f"  val={val_loss:.4f}" if val_loss is not None else ""
                print(
                    f"[{epoch:4d}/{n_epochs}] "
                    f"loss={epoch_loss:.4f} | "
                    f"GY={self.history['L_GY'][-1]:.4f}  "
                    f"conf={self.history['L_conf'][-1]:.4f}  "
                    f"GA={self.history['L_GA'][-1]:.4f}"
                    f"{val_str}"
                )

        return self.history

    # ── Save / load ───────────────────────────────────────────────────────────

    def save(self, path: str):
        """Save EMA model weights and training state."""
        torch.save({
            'model_state':     self.model.state_dict(),
            'ema_state':       self.ema.model.state_dict(),
            'opt_main_state':  self.opt_main.state_dict(),
            'opt_adv_state':   self.opt_adv.state_dict(),
            'global_step':     self.global_step,
            'history':         self.history,
            'config':          self.config,
        }, path)

    def load(self, path: str):
        """Restore from a checkpoint saved with save()."""
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state'])
        self.ema.model.load_state_dict(ckpt['ema_state'])
        self.opt_main.load_state_dict(ckpt['opt_main_state'])
        self.opt_adv.load_state_dict(ckpt['opt_adv_state'])
        self.global_step = ckpt['global_step']
        self.history = ckpt['history']
