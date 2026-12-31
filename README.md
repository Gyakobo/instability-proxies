# instability-proxies

**Do small-scale proxies for Transformer training instabilities hold at TinyStories scale? A replication of
Wortsman et al. (2024) on a single consumer GPU.**

Wortsman et al. (ICLR 2024, *Small-scale proxies for large-scale Transformer training instabilities*) show that two
instabilities reported in large Transformers, attention-logit growth and output-logit divergence, also appear in
small models trained at high learning rates, and that the large-scale fixes (qk-layernorm, z-loss) work there too.
They summarise each learning-rate curve with **LR sensitivity**, the expected gap to the best loss across a three-decade
lr grid. Their smallest models have about 1M non-embedding parameters but are trained for 13B tokens of C4 on TPUs.
This repo asks whether the same picture holds for models of 0.4M to 25M non-embedding parameters (85M held out), trained for 50M
tokens of TinyStories on one RTX 3070 Ti.

## Research questions
1. **RQ1 (attention logits):** without qk-layernorm, does the max attention logit grow at high lr, and does the loss
   suffer? Does LR sensitivity rise with size, and does qk-layernorm remove the growth and lower the sensitivity?
2. **RQ2 (output logits):** without weight decay or z-loss, does log Z drift away from 0, and does z-loss fix it?
3. **RQ3 (other interventions, Sec. 3.2 of the paper):** independent vs coupled weight decay, warm-up length, AdamW eps.
   Includes a check of the paper's claim that eps 1e-8 is too large: is the gradient RMS anywhere near eps at this scale?
4. **RQ4 (prediction):** fitting the max attention logit at s1–s4, can we say in advance which learning rates fail at
   the held-out size s5? The prediction is written and committed before s5 is run.

## Setup (fixed across all runs)
- GPT following the paper: pre-norm, no biases, rotary embeddings, GELU MLP (4x), **untied** output head, per-head
  qk-layernorm when on. Width, depth and heads scaled together, head dim 64:

  | size | width | layers | heads | non-emb. params |
  |---|---|---|---|---|
  | s1 | 128 | 2 | 2 | 0.39M |
  | s2 | 256 | 4 | 4 | 3.15M |
  | s3 | 384 | 6 | 6 | 10.6M |
  | s4 | 512 | 8 | 8 | 25.2M |
  | s5 (held out) | 768 | 12 | 12 | 85.0M |
- TinyStories, GPT-2 BPE, context 512, 16,384 tokens/step, 50M tokens per run (3,051 steps), bf16 autocast.
- AdamW (β = 0.9, 0.95, eps 1e-8), grad-norm clip 1.0, linear warm-up 5 % then cosine to 1e-5 (as in the paper).
- lr grid: {3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1}, the paper's grid.
- z-loss coefficient 1e-4 when on. Core runs use no weight decay (the paper's setting for output-logit divergence).
- Logged: validation loss on 40 fixed batches every 250 steps; every 50 steps on one fixed batch of 8 sequences, the
  max attention logit and mean |q|, |k| per layer and mean log Z; gradient RMS (before clipping) every 250 steps.
- A run whose validation loss rises more than 0.5 above its initial loss is stopped and counted as diverged
  (its loss counts as the initial loss in LR sensitivity, as in the paper's definition).

Differences from the paper: far fewer tokens (50M vs 13B), smaller batch (16k vs 131k tokens), TinyStories instead of
C4, GPT-2 BPE instead of a 32k SentencePiece vocabulary, PyTorch with fp32 weights and bf16 autocast instead of JAX
on TPU. µP is left out (studied in our earlier work on lr transfer).

## Running it
```bash
pip install -r requirements.txt
python tests/test_model.py                    # unit tests (CPU, seconds)
python prepare_data.py                        # only if no existing tokenisation is found (see below)
python sweep.py configs/0_smoke.yaml          # pipeline check, a few minutes
python sweep.py configs/1_pilot.yaml          # go/no-go: s4, qk-LN off vs on (14 runs, all reused by the core)
python sweep.py configs/2_core.yaml           # main grid: 112 runs
python analyze.py                             # tables -> analysis/, figures -> figures/
python sweep.py configs/3_interventions.yaml  # 84 runs
python sweep.py configs/4_seeds.yaml          # 56 runs
python predict.py && git add predictions && git commit -m "s5 predictions"   # BEFORE the next line
python sweep.py configs/5_predict.yaml        # 7 runs at s5
python predict.py --check
python analyze.py
```
- Sweeps are resumable: finished runs (`results/<run_id>.json`) are skipped. `python sweep.py <config> --list` shows progress.
- Out of memory: set `batch_size: 16` and `grad_accum: 2` in that config (same tokens/step).
- `torch.compile` is on by default (CUDA only) and needs a C compiler; without one train.py warns and runs uncompiled.
  Keep the same setting for every run (each result records `compiled`).
- Data: if `data/tinystories/` has no `.bin` files, train.py uses `$TS_DATA_DIR`, then `../muon-lr-transfer/data/tinystories`,
  `../wsd-replication/data`, `../loss-curve-laws/data` (same tokenisation). Run `prepare_data.py` only if none exists.

**Time budget.** Check the tok/s printed by the pilot, then `hours ≈ Σ 50M / tok_s / 3600`. Diverged runs stop early.

## Outputs
- `results/*.json`: one per run (config, loss curve, probes, gradient RMS, timing).
- `analysis/runs.csv`, `analysis/lr_sensitivity_by_seed.csv`, `analysis/lr_sensitivity.csv`.
- `figures/fig1`–`fig6`: loss vs lr, LR sensitivity vs size, attention logits, log Z, other interventions, gradient RMS.
- `predictions/s5.json` (committed before the s5 runs) and `predictions/s5_check.json`.

## Reference
M. Wortsman et al., "Small-scale proxies for large-scale Transformer training instabilities," ICLR 2024. arXiv:2309.14322.
