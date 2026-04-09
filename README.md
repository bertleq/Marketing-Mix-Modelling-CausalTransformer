# CT-MMM: Causal Transformer for Media Mix Modeling

A deep learning replacement for classical Media Mix Modeling (MMM) built on the
**Causal Transformer** (Melnychuk, Frauen & Feuerriegel, ICML 2022).

Classical MMM encodes domain knowledge as hand-crafted operators: the Hill equation
for saturation, Adstock for carryover, and linear regression for channel attribution.
This package replaces all of that with a single trained transformer that learns these
dynamics end-to-end from observational data, removes confounding bias via an
adversarial loss, and estimates channel contributions through proper causal inference
(Average Treatment Effects).

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Installation](#installation)
3. [Data Format](#data-format)
4. [Quickstart](#quickstart)
5. [Multimodal Creative Inputs](#multimodal-creative-inputs)
6. [Training](#training)
7. [MAP Prior](#map-prior)
8. [Channel Attribution and ATE](#channel-attribution-and-ate)
9. [Configuration Reference](#configuration-reference)
10. [Design Decisions](#design-decisions)

---

## Architecture Overview

The model is a direct adaptation of the CT paper to the MMM domain.

### Mapping from healthcare to marketing

| CT paper (healthcare)      | CT-MMM (marketing)                                  |
|----------------------------|-----------------------------------------------------|
| `A_t` treatments           | Media spend per channel at time `t`                 |
| `X_t` time-varying cov.    | Control variables: price index, seasonality, temp.  |
| `Y_t` outcomes             | Sales / revenue / conversions                       |
| `V`   static covariates    | Brand / market features fixed over time             |
| Treatment intervention     | Counterfactual spend scenario for ATE               |

### Processing pipeline

```
spend [B, T, K]          controls [B, T, C]      outcomes [B, T, n_y]
     |                         |                         |
     v                         v                         v
ChannelTokenizer         Linear + LN              Linear + LN
     |
  token_{k,t} = channel_emb[k]
              + spend_proj(fourier(spend_{k,t}))
              + text_proj[k]           (optional, static)
              + img_proj[k]            (optional, static)
     |
ChannelAttention (full, across K channels, within each time step)
     |
mean pool over K
     |                         |                         |
     v                         v                         v
 A stream [B,T,d]          X stream [B,T,d]         Y stream [B,T,d]
     \                         |                        /
      \_______   B × MultiInputBlock   _______________/
               |    self-attn (causal, rel PE)       |
               |    cross-attn A↔X, A↔Y, X↔Y        |
               |    + static V, feed-forward          |
               |___________________________________|
                                |
                    mean(A^B, X^B, Y^B)
                                |
                         repr_proj (ELU)
                                |
                           Φ_t [B, T, d_repr]
                          /                 \
                    G_Y(Φ_t, spend_t)      G_A(Φ_t)
                          |                    |
                     y_pred [B,T,n_y]     a_pred [B,T,K]
                  (outcome prediction)   (CDC adversarial)
```

### Key components

**Channel tokenizer with Fourier spend encoding**

Each channel is represented as a token whose *identity* comes from a learned
embedding `channel_emb[k] ∈ R^d` (analogous to a word embedding) and whose
*value* comes from Fourier features of the normalised spend:

```
fourier(x) = [ sin(2π·2^0·x), cos(2π·2^0·x),
               sin(2π·2^1·x), cos(2π·2^1·x),
               ...
               sin(2π·2^F·x), cos(2π·2^F·x) ]
```

This is borrowed from NeRF / Fourier Feature Networks and lets the model
distinguish fine-grained spend differences across the full dynamic range.
Creative embeddings (text, image) are added as static per-channel offsets.

**Channel self-attention**

Before the main CT blocks, a non-causal multi-head self-attention layer runs
across the K channel tokens at each time step independently. This captures
cross-channel spend interactions (e.g. TV + paid social synergy) before
the temporal modelling begins.

**Three-stream causal transformer (B blocks)**

Faithfully follows the CT paper (Fig. 1). Each `MultiInputBlock` contains
three `StreamLayer` modules (one per stream) each with:
- Masked causal self-attention with shared relative positional encoding (Shaw et al. 2018)
- Two cross-attention layers attending to the other two streams (also causally masked)
- Static covariate vector `V` added to the pooled cross-attention output
- Position-wise feed-forward network (ReLU)
- Pre-LN residual connections throughout

The relative PE is shared across all heads, all blocks, and all three streams
(as specified in the CT paper). Total PE parameters: `2 × (lmax + 1) × (d_model / n_heads)`.

**Balanced representation Φ_t**

```
Φ_t = ELU( Linear( (A^B_t + X^B_t + Y^B_t) / 3 ) )
```

This is the confounding-free representation trained to be simultaneously
predictive of outcomes and non-predictive of spend (CDC loss).

**Output heads**

- `G_Y(Φ_t, spend_t)` — predicts `Y_{t+1}`. Receives raw normalised spend so that
  counterfactual ATEs can be computed by swapping spend without re-engineering the head.
- `G_A(Φ_t)` — predicts normalised spend per channel from `Φ_t` (adversarial only).

---

## Installation

```bash
pip install torch          # PyTorch >= 2.0 recommended
```

The package has no other dependencies. Clone or copy `mmm_transformer/` into your project.

```python
from mmm_transformer import (
    MMMConfig, CausalTransformerMMM,
    MMMDataset, MMMTrainer,
    ATEEstimator, BudgetScenario,
)
```

---

## Data Format

All tensors should be provided as `torch.Tensor` with the following shapes:

| Tensor     | Shape        | Description                                             | Required |
|------------|--------------|---------------------------------------------------------|----------|
| `spend`    | `[N, T, K]`  | Raw media spend (any currency unit)                     | Yes      |
| `controls` | `[N, T, C]`  | Time-varying control variables                          | Yes      |
| `outcomes` | `[N, T, n_y]`| Target variable(s) — sales, revenue, conversions        | Yes      |
| `static`   | `[N, S]`     | Static market/brand features                            | No       |
| `text_emb` | `[K, D_text]`| Pre-computed text creative embedding per channel        | No       |
| `img_emb`  | `[K, D_img]` | Pre-computed image creative embedding per channel       | No       |

Where:
- `N` = number of markets (batch dimension)
- `T` = number of time steps (weeks) — 156 for 3 years of weekly data
- `K` = number of media channels
- `C` = number of control variables
- `n_y` = number of outcome variables (typically 1)

**Normalisation is handled automatically** by `MMMDataset`:
- Spend → divided by per-channel maximum from the training split → `[0, 1]`
- Controls → z-scored (mean 0, std 1) per feature, using training statistics
- Outcomes → z-scored per variable, using training statistics
- Creative embeddings → not normalised (embedding space structure is preserved)

Normalisation statistics computed on the training split are propagated to
validation and test splits to prevent data leakage.

---

## Quickstart

```python
import torch
from mmm_transformer import (
    MMMConfig, CausalTransformerMMM,
    MMMDataset, MMMTrainer,
    ATEEstimator, BudgetScenario,
)

# ── 1. Configure the model ────────────────────────────────────────────────────
cfg = MMMConfig(
    n_channels=20,
    n_controls=8,
    n_outcomes=1,
    n_static=4,
    d_model=128,
    n_heads=4,
    n_blocks=3,
    batch_size=8,
    max_seq_len=156,    # 3 years × 52 weeks
)

# ── 2. Build dataset ──────────────────────────────────────────────────────────
# spend, controls, outcomes: torch tensors in the shapes described above
dataset = MMMDataset(spend, controls, outcomes, static=static)
train_ds, val_ds, test_ds = dataset.temporal_split(val_weeks=12, test_weeks=12)

# ── 3. Train ──────────────────────────────────────────────────────────────────
model = CausalTransformerMMM(cfg)
trainer = MMMTrainer(model, cfg, device='cuda')
trainer.fit(train_ds, val_ds, n_epochs=200)
trainer.save('checkpoint.pt')

# ── 4. Channel attribution ────────────────────────────────────────────────────
ate = ATEEstimator(trainer.ema.model)   # always use EMA model for inference

attribution = ate.channel_attribution(
    train_ds.spend, train_ds.controls, train_ds.outcomes,
    channel_names=['TV', 'Digital', 'OOH', ...],
)
print(attribution['attribution_pct'])   # % of sales attributed to each channel

# ── 5. Budget shift scenario ──────────────────────────────────────────────────
scenario = BudgetScenario(from_channel=0, to_channel=2, fraction=0.20)
result = ate.budget_shift_ate(scenario, ...)
print(result['ate_total'])   # total sales lift from moving 20% of ch0 budget to ch2
```

---

## Multimodal Creative Inputs

The model accepts pre-computed embeddings from any visual or language encoder
(CLIP, BERT, Flamingo, etc.). These are **static per channel** (one embedding
per channel, not per week) and represent the creative identity of each channel
over the campaign period.

**Computing embeddings offline (example with CLIP):**

```python
import clip
import torch

clip_model, preprocess = clip.load('ViT-B/32')

# Image embeddings — one representative creative per channel
images = [preprocess(img) for img in channel_creatives]     # list of K images
img_emb = clip_model.encode_image(torch.stack(images))      # [K, 512]

# Text embeddings — one copy brief per channel
texts = clip.tokenize(channel_copy_briefs)                   # list of K strings
text_emb = clip_model.encode_text(texts)                     # [K, 512]
```

**Passing embeddings to the model:**

```python
cfg = MMMConfig(
    n_channels=20,
    text_emb_dim=512,    # must match encoder output dim
    image_emb_dim=512,
    creative_proj_dim=64,
)

dataset = MMMDataset(
    spend, controls, outcomes,
    text_emb=text_emb,   # [K, 512]
    img_emb=img_emb,     # [K, 512]
)
```

The `ChannelTokenizer` projects each embedding through a 2-layer MLP
(`D → creative_proj_dim → d_model`) and adds it as a static offset to the
channel token before the temporal transformer. Both modalities can be used
independently or together.

---

## Training

### Adversarial training procedure

The trainer implements the two-step adversarial update from the CT paper,
adapted for continuous spend:

**Step A — Update G_A only (`θ_A`):**

The adversarial head learns to predict normalised spend per channel from the
detached representation `Φ_t`:

```
L_GA = MSE( G_A(Φ_t.detach()), a_normalised )
```

**Step B — Update encoder + G_Y (`θ_R`, `θ_Y`):**

The representation is trained to predict outcomes and to *confuse* G_A:

```
L_GY   = MSE( G_Y(Φ_t, spend_t)[:, :-1], outcomes[:, 1:] )    # factual loss
L_conf = α × MSE( G_A(Φ_t), 0.5 )                             # confusion loss
total  = L_GY + L_conf                                          [+ λ × L_prior]
```

The confusion target `0.5` is the midpoint of `[0, 1]` — the "I don't know"
prediction for a normalised continuous value, analogous to the uniform distribution
used in the categorical CDC loss.

**EMA stabilisation (Eq. 20 of CT paper):**

After every step, all parameters are smoothed:

```
θ_EMA ← β × θ_EMA + (1 − β) × θ
```

The EMA model (`trainer.ema.model`) is used for all evaluation and ATE computation.

### Training loop

```python
trainer = MMMTrainer(model, cfg, device='cuda')
history = trainer.fit(
    train_ds,
    val_ds,
    n_epochs=200,
    log_every=10,
)
# history keys: train_loss, val_loss, L_GY, L_conf, L_GA, L_prior
```

Progress log format:
```
[  50/200] loss=0.4231 | GY=0.3891  conf=0.0340  GA=0.1124  val=0.4519
```

### Checkpointing

```python
trainer.save('run_v1.pt')   # saves model, EMA, optimisers, history, config
trainer.load('run_v1.pt')   # full restore
```

---

## MAP Prior

The MAP prior encodes business knowledge as a soft regularisation term,
analogous to prior distributions in Bayesian MMM. It is optional
(`use_map_prior=False` by default).

### Mode 1 — Sign prior (gradient-based, no extra compute)

Encodes knowledge that certain channels must have a positive or negative
effect on sales. Implemented via a single autograd call on the batch,
with no additional forward pass:

```
L_sign_k = ReLU( −s_k × mean_{t,b}[ ∂ŷ/∂a_k ] )
```

Where `s_k ∈ {+1, −1}` is the expected sign of channel k's marginal effect.
The hinge ensures the loss is zero when the sign is already correct.

```python
cfg = MMMConfig(
    use_map_prior=True,
    map_prior_weight=0.1,
    map_prior_every_n_steps=10,
    # +1: expected positive ROI, -1: expected negative, 0: unknown
    channel_ate_sign_prior=[+1, +1, +1, 0, +1, -1, ...],
)
```

### Mode 2 — Gaussian ROI prior

Encodes quantitative knowledge from previous MMM studies or expert estimates
as a Gaussian prior on the ATE of each channel. Applied every N training steps:

```
L_roi_k = (ATE_k − μ_k)² / (2 σ_k²)
```

```python
cfg = MMMConfig(
    use_map_prior=True,
    channel_roi_prior_mean=[0.15, 0.08, 0.22, ...],   # expected ATEs
    channel_roi_prior_std= [0.05, 0.03, 0.08, ...],   # uncertainty
)
```

Both modes can be combined. The total prior loss is:

```
L_prior = L_sign + L_gaussian_roi
total   = L_GY + L_conf + map_prior_weight × L_prior
```

---

## Channel Attribution and ATE

All attribution methods live in `ATEEstimator` and operate on the **EMA model**.
Two forward passes are run per scenario — factual and counterfactual — and their
difference is the causal effect.

```python
ate = ATEEstimator(trainer.ema.model)
```

### Hold-out attribution (full decomposition)

Sets spend on channel `k` to zero for all time steps and measures the drop in
predicted sales. Repeats for every channel.

```python
result = ate.channel_attribution(
    spend, controls, outcomes, static,
    text_emb=text_emb, img_emb=img_emb,
    channel_names=['TV', 'Digital', 'Radio', ...],
)

result['attribution']       # [K, n_y]  absolute ATE per channel
result['attribution_pct']   # [K, n_y]  as % of total predicted sales
```

### Budget shift scenario

Moves a fraction `f` of channel `i`'s budget to channel `j` and estimates
the resulting change in sales.

```python
scenario = BudgetScenario(
    from_channel=0,   # reduce
    to_channel=3,     # increase
    fraction=0.20,    # move 20%
    name='TV→Digital 20%',
)

result = ate.budget_shift_ate(scenario, spend, controls, outcomes)
result['ate_weekly']   # [T-1, n_y]  per-week effect
result['ate_total']    # [n_y]       total effect over horizon
result['ate_pct']      # [n_y]       as % of total factual sales
```

For a pure hold-out (remove all spend from channel `k`):

```python
BudgetScenario(from_channel=k)           # fraction=1.0, to_channel=None
```

### Marginal ROI

Finite-difference approximation of `∂ŷ/∂a_k` — the predicted sales lift from
spending one additional normalised unit on each channel, averaged over all
markets and weeks.

```python
roi = ate.marginal_roi(spend, controls, outcomes)   # [K, n_y]
```

### Saturation / response curves

Sweeps channel `k`'s spend from 0 to 1 while holding all other channels at
observed levels. The learned analogue of the Hill saturation curve.

```python
curves = ate.roi_curves(channel=0, spend=spend, controls=controls, outcomes=outcomes)
curves['spend_levels']   # [n_points]       normalised spend axis
curves['response']       # [n_points, n_y]  predicted outcome at each level
curves['incremental']    # [n_points, n_y]  lift above zero-spend baseline
```

### Batch scenario evaluation

```python
scenarios = [
    BudgetScenario(from_channel=0, to_channel=1, fraction=0.1),
    BudgetScenario(from_channel=0, to_channel=2, fraction=0.2),
    BudgetScenario(from_channel=0),  # full hold-out
]
results = ate.evaluate_scenarios(scenarios, spend, controls, outcomes)
```

---

## Configuration Reference

All hyperparameters are set via `MMMConfig`. Defaults target a 20-channel,
3-year weekly dataset (~2.1M parameters).

| Parameter               | Default | Description                                                   |
|-------------------------|---------|---------------------------------------------------------------|
| `n_channels`            | 20      | K: number of media channels                                   |
| `n_controls`            | 8       | C: number of time-varying control variables                   |
| `n_outcomes`            | 1       | Number of target variables                                    |
| `n_static`              | 0       | Number of static market features (0 = disabled)               |
| `text_emb_dim`          | 0       | Input dim of text creative embeddings (0 = disabled)          |
| `image_emb_dim`         | 0       | Input dim of image creative embeddings (0 = disabled)         |
| `creative_proj_dim`     | 64      | Hidden dim in creative projection MLP                         |
| `d_model`               | 128     | Hidden dimension of all three transformer streams             |
| `n_heads`               | 4       | Number of attention heads (`d_model` must be divisible)       |
| `n_blocks`              | 3       | B: number of stacked multi-input transformer blocks           |
| `d_ff`                  | 256     | Feed-forward inner dimension                                  |
| `d_repr`                | 64      | Balanced representation dimension (output of `repr_proj`)     |
| `n_fc`                  | 128     | Hidden units in `G_Y` and `G_A` heads                         |
| `n_fourier_freqs`       | 16      | Number of Fourier frequency bands for spend encoding          |
| `max_log_freq`          | 4.0     | Max frequency = `2^max_log_freq` in Fourier encoding          |
| `lmax`                  | 13      | Max relative temporal distance (weeks) in shared PE           |
| `n_channel_heads`       | 4       | Heads for cross-channel attention                             |
| `dropout`               | 0.1     | Dropout rate (attentional + feed-forward)                     |
| `alpha`                 | 1.0     | Weight of CDC confusion loss                                  |
| `ema_beta`              | 0.999   | EMA smoothing for adversarial stability                       |
| `lr`                    | 3e-4    | Learning rate for both AdamW optimisers                       |
| `weight_decay`          | 1e-4    | L2 regularisation                                             |
| `batch_size`            | 8       | Number of markets per batch                                   |
| `max_seq_len`           | 156     | Maximum sequence length (pre-allocated causal mask)           |
| `grad_clip`             | 1.0     | Gradient norm clipping                                        |
| `use_map_prior`         | False   | Enable MAP prior loss                                         |
| `map_prior_weight`      | 0.1     | Scale factor for total prior loss                             |
| `map_prior_every_n_steps` | 10   | Frequency of MAP prior computation during training            |
| `channel_ate_sign_prior` | None  | List of `{+1, -1, 0}` sign priors, one per channel            |
| `channel_roi_prior_mean` | None  | List of expected ATEs, one per channel                        |
| `channel_roi_prior_std`  | None  | List of prior standard deviations, one per channel            |

**Approximate parameter counts:**

| `n_channels` | `d_model` | `n_blocks` | Parameters |
|-------------|-----------|------------|------------|
| 20          | 128       | 3          | 2.1M       |
| 40          | 128       | 3          | 2.1M       |
| 40          | 256       | 3          | 7.2M       |

Parameter count is largely independent of `n_channels` because the channel
tokenizer uses a compact per-channel embedding table and the transformer operates
on the pooled treatment stream.

---

## Design Decisions

**Why not adstock/saturation?**
The transformer learns arbitrary temporal patterns (including carryover and
saturation) from data, without assuming a specific functional form. The causal
mask ensures that the model cannot look forward in time, preserving the causal
direction.

**Why Fourier encoding for spend values?**
Spend is a continuous scalar. A learned linear projection would map it to a
d-dimensional vector, but would not easily distinguish fine-grained differences
near zero (common with sparse channels). Fourier features span a large dynamic
range and provide a strong inductive bias for smooth functions of spend.

**Why channel tokens and cross-channel attention?**
Rather than flattening K channels into a single vector at each time step, each
channel is first represented independently, then allowed to interact via attention.
This lets the model discover synergies and substitution effects between channels
before the temporal dynamics are modelled.

**Why a continuous CDC loss?**
The original CT paper uses categorical treatments (apply/don't apply). In MMM
spend is continuous. The continuous adaptation preserves the same adversarial
structure: G_A learns to predict spend from Φ_t (analogous to learning to predict
the treatment category), while Φ_t is trained to output a constant `0.5` (analogous
to being uniformly confused over the treatment category).

**Why MAP rather than full Bayes?**
Full variational inference over transformer weights is computationally prohibitive
and typically offers marginal accuracy gains over MAP with a well-specified prior
on limited MMM data. The gradient-based sign prior adds no computational overhead
and is robust to prior misspecification (hinge loss ignores correct-sign channels).

**Why EMA?**
Adversarial training is inherently unstable. The EMA model smooths oscillations
in the θ_R vs θ_A equilibrium and consistently produces better representations
at evaluation time than the last-iterate model.

**Reference**

Melnychuk, V., Frauen, D., & Feuerriegel, S. (2022).
*Causal Transformer for Estimating Counterfactual Outcomes.*
ICML 2022. [arXiv:2204.07258](https://arxiv.org/abs/2204.07258)
