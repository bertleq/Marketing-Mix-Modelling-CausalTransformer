"""Average Treatment Effect estimation for the CT-MMM.

Replaces the classical MMM attribution methods (budget decomposition from regression
coefficients) with a proper causal estimand via do-calculus:

    ATE_scenario = E[ Y( do(A = A_cf) ) − Y( do(A = A_obs) ) ]

The CT model, trained with the CDC loss, produces treatment-invariant representations
Φ_t that (ideally) are not confounded by time-varying factors correlated with spend.
Counterfactual prediction is then achieved by swapping the spend tensor in a full
forward pass — this is the g-computation / marginal structural model approach.

Four ATE utilities:

1. budget_shift_ate      — evaluate any BudgetScenario (shift f% from channel i to j)
2. channel_attribution   — hold-out ATE for every channel (full decomposition)
3. marginal_roi          — finite-difference ∂ŷ/∂a_k per channel
4. roi_curves            — saturation-like response curve per channel (0→max spend)

BudgetScenario dataclass:
    from_channel: int        — channel whose budget is reduced
    to_channel:   int|None   — channel that receives the budget (None = hold-out / remove)
    fraction:     float      — fraction of from_channel spend that is reallocated (default 1.0)
    name:         str        — human-readable label for reporting
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from .model import CausalTransformerMMM


@dataclass
class BudgetScenario:
    """Defines a counterfactual budget allocation for ATE computation.

    Examples:
        BudgetScenario(from_channel=0)                      # full hold-out of channel 0
        BudgetScenario(from_channel=0, to_channel=1, fraction=0.2)  # move 20% ch0→ch1
        BudgetScenario(from_channel=2, fraction=0.5)        # halve ch2, redistribute nowhere
    """
    from_channel: int
    to_channel: Optional[int] = None   # None = remove budget entirely
    fraction: float = 1.0              # 1.0 = full hold-out / full shift
    name: str = ""

    def __post_init__(self):
        assert 0.0 <= self.fraction <= 1.0, "fraction must be in [0, 1]"
        if not self.name:
            if self.to_channel is None:
                self.name = f"hold_out_ch{self.from_channel}"
            else:
                self.name = f"shift_{int(self.fraction*100)}pct_ch{self.from_channel}→ch{self.to_channel}"

    def apply(self, spend: torch.Tensor) -> torch.Tensor:
        """Return a modified spend tensor [B, T, K] without modifying the original."""
        cf = spend.clone()
        delta = cf[:, :, self.from_channel] * self.fraction
        cf[:, :, self.from_channel] -= delta
        if self.to_channel is not None:
            cf[:, :, self.to_channel] += delta
        return cf


class ATEEstimator:
    """Compute Average Treatment Effects and marginal ROI for the CT-MMM.

    All public methods operate on the *EMA model* (passed at construction), run
    in eval mode, and return tensors on the same device as the input.

    Shapes throughout:
        B   = number of markets
        T   = number of time steps
        K   = number of channels
        n_y = number of outcome variables
    """

    def __init__(self, model: CausalTransformerMMM):
        self.model = model

    # ── Internal helper ───────────────────────────────────────────────────────

    @torch.no_grad()
    def _predict(
        self,
        spend: torch.Tensor,
        controls: torch.Tensor,
        outcomes: torch.Tensor,
        static: Optional[torch.Tensor],
        text_emb: Optional[torch.Tensor],
        img_emb: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Full forward pass → y_pred [B, T, n_y]."""
        self.model.eval()
        return self.model(spend, controls, outcomes, static, text_emb, img_emb)['y_pred']

    # ── 1. Budget shift / hold-out ATE ───────────────────────────────────────

    def budget_shift_ate(
        self,
        scenario: BudgetScenario,
        spend: torch.Tensor,        # [B, T, K]
        controls: torch.Tensor,     # [B, T, C]
        outcomes: torch.Tensor,     # [B, T, n_y]
        static: Optional[torch.Tensor] = None,
        text_emb: Optional[torch.Tensor] = None,
        img_emb: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Estimate the effect of a budget reallocation (Eq. 1 of CT paper applied to MMM).

        Returns:
            ate_weekly   [T-1, n_y]  per-week causal effect (ŷ_cf − ŷ_obs, prediction horizon)
            ate_total    [n_y]       summed ATE over the full horizon
            ate_pct      [n_y]       ATE as a percentage of the factual total outcome
            y_obs        [B, T, n_y] factual predictions
            y_cf         [B, T, n_y] counterfactual predictions
        """
        args = (controls, outcomes, static, text_emb, img_emb)
        y_obs = self._predict(spend, *args)                              # [B, T, n_y]
        y_cf  = self._predict(scenario.apply(spend), *args)             # [B, T, n_y]

        # Shift: prediction at t → outcome at t+1
        delta = y_cf[:, :-1] - y_obs[:, :-1]                           # [B, T-1, n_y]
        ate_weekly = delta.mean(dim=0)                                   # [T-1, n_y]
        ate_total  = ate_weekly.sum(dim=0)                               # [n_y]

        obs_total = y_obs[:, :-1].mean(dim=0).sum(dim=0).clamp(min=1e-8)
        ate_pct   = ate_total / obs_total * 100.0                        # [n_y]

        return {
            'scenario':   scenario.name,
            'ate_weekly': ate_weekly,
            'ate_total':  ate_total,
            'ate_pct':    ate_pct,
            'y_obs':      y_obs,
            'y_cf':       y_cf,
        }

    # ── 2. Full channel attribution ───────────────────────────────────────────

    def channel_attribution(
        self,
        spend: torch.Tensor,
        controls: torch.Tensor,
        outcomes: torch.Tensor,
        static: Optional[torch.Tensor] = None,
        text_emb: Optional[torch.Tensor] = None,
        img_emb: Optional[torch.Tensor] = None,
        channel_names: Optional[List[str]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Hold-out ATE for every channel — full sales decomposition.

        For each channel k:
          ATE_k = E[ Y(A_obs) − Y(A_{−k}) ]
        where A_{−k} sets channel k's spend to 0 for all time steps.

        Returns:
            attribution       [K, n_y]  hold-out ATE per channel
            attribution_pct   [K, n_y]  as % of total factual outcome
            channel_names     list[str] (if provided, else ch0, ch1, …)
        """
        K = spend.shape[-1]
        args = (controls, outcomes, static, text_emb, img_emb)
        y_obs = self._predict(spend, *args)                              # [B, T, n_y]
        obs_total = y_obs[:, :-1].mean(dim=0).sum(dim=0).clamp(min=1e-8)

        attributions = []
        for k in range(K):
            s = BudgetScenario(from_channel=k, to_channel=None, fraction=1.0)
            y_cf = self._predict(s.apply(spend), *args)
            # Positive value = channel k contributes positively to sales
            ate_k = (y_obs[:, :-1] - y_cf[:, :-1]).mean(dim=0).sum(dim=0)  # [n_y]
            attributions.append(ate_k)

        attribution = torch.stack(attributions, dim=0)                  # [K, n_y]
        attribution_pct = attribution / obs_total * 100.0

        names = channel_names or [f'ch{k}' for k in range(K)]
        return {
            'attribution':     attribution,
            'attribution_pct': attribution_pct,
            'channel_names':   names,
        }

    # ── 3. Marginal ROI ───────────────────────────────────────────────────────

    def marginal_roi(
        self,
        spend: torch.Tensor,
        controls: torch.Tensor,
        outcomes: torch.Tensor,
        static: Optional[torch.Tensor] = None,
        text_emb: Optional[torch.Tensor] = None,
        img_emb: Optional[torch.Tensor] = None,
        eps: float = 1e-3,
    ) -> torch.Tensor:
        """Marginal ROI via finite differences: (ŷ(a_k + ε) − ŷ(a_k)) / ε.

        Averaged over B markets and T time steps.
        Returns: [K, n_y]
        """
        K = spend.shape[-1]
        args = (controls, outcomes, static, text_emb, img_emb)
        y_base = self._predict(spend, *args)                            # [B, T, n_y]
        base_mean = y_base[:, :-1].mean(dim=(0, 1))                    # [n_y]

        rois = []
        for k in range(K):
            perturbed = spend.clone()
            perturbed[:, :, k] = (perturbed[:, :, k] + eps).clamp(0.0, 1.0)
            y_pert = self._predict(perturbed, *args)
            dy = (y_pert[:, :-1].mean(dim=(0, 1)) - base_mean) / eps   # [n_y]
            rois.append(dy)

        return torch.stack(rois, dim=0)                                  # [K, n_y]

    # ── 4. Saturation / response curves ───────────────────────────────────────

    def roi_curves(
        self,
        channel: int,
        spend: torch.Tensor,
        controls: torch.Tensor,
        outcomes: torch.Tensor,
        static: Optional[torch.Tensor] = None,
        text_emb: Optional[torch.Tensor] = None,
        img_emb: Optional[torch.Tensor] = None,
        n_points: int = 30,
    ) -> Dict[str, torch.Tensor]:
        """Saturation-like response curve for a single channel.

        Sweeps channel k's spend from 0 to 1 while keeping other channels
        at their observed levels.  This is the deep-learning analogue of the
        Hill saturation curve in classical MMM.

        Returns:
            spend_levels  [n_points]       normalised spend values swept
            response      [n_points, n_y]  mean predicted outcome at each level
            incremental   [n_points, n_y]  response[i] − response[0]  (lift over zero)
        """
        spend_levels = torch.linspace(0.0, 1.0, n_points, device=spend.device)
        responses = []

        args = (controls, outcomes, static, text_emb, img_emb)
        for level in spend_levels:
            mod = spend.clone()
            mod[:, :, channel] = level
            y = self._predict(mod, *args)
            responses.append(y[:, :-1].mean(dim=(0, 1)))               # [n_y]

        response = torch.stack(responses, dim=0)                        # [n_points, n_y]
        incremental = response - response[0:1]

        return {
            'spend_levels': spend_levels,
            'response':     response,
            'incremental':  incremental,
        }

    # ── 5. Multi-scenario batch evaluation ────────────────────────────────────

    def evaluate_scenarios(
        self,
        scenarios: List[BudgetScenario],
        spend: torch.Tensor,
        controls: torch.Tensor,
        outcomes: torch.Tensor,
        static: Optional[torch.Tensor] = None,
        text_emb: Optional[torch.Tensor] = None,
        img_emb: Optional[torch.Tensor] = None,
    ) -> List[Dict]:
        """Run budget_shift_ate for a list of scenarios and return results."""
        return [
            self.budget_shift_ate(s, spend, controls, outcomes, static, text_emb, img_emb)
            for s in scenarios
        ]
