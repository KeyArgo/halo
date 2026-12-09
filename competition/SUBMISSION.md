# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini` (base revision `fcd43a42`)
- Best-use tracks: `modal`, `openrouter`
- Team lead: `@KeyArgo`
- Branch of the public fork that holds the final code: `ft-inkling-co`

## What changed and why

Legal Q&A assistants often hallucinate plausible-sounding rules or cite passages that do not support their claims. Using Halo, we post-trained `thinkingmachines/Inkling-2-Mini` with single-stage LoRA SFT on case-disjoint Colorado appellate passages so that every legal claim must quote the supporting passage verbatim in double quotes with its bracketed citation `[n]`, and when the provided passages do not answer the question the model must refuse cleanly (`The provided passages do not answer this question.`) without naming any external authority. Because grounding is verified mechanically by our deterministic checker (`entry/colorado_data/check.py`), every training row and evaluation result is reproducible without an LLM judge.

## Result

Measured on 1× H200 (Modal, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`), `thinkingmachines/Inkling-2-Mini` (`fcd43a42`), `max_length=4096`, `max_new_tokens=600`, greedy decoding (`do_sample=False`), **3 independent training seeds (`42`, `7`, `123`)**:

- Held-out Colorado 306 (36 unseen cases), pair-balanced: **57.8% (base) → 86.06% ± 0.50% (Counterfactual SFT `cf-v1`, 3 seeds: 42 = 85.62%, 7 = 85.95%, 123 = 86.60%)**. On pre-registered seed 42, 36-case-clustered paired bootstrap 95% CIs (`B=5000`): **+27.78 pp vs. base** `[+23.36, +32.24]` and **+24.18 pp vs. prompt-only (61.4%)** `[+17.78, +30.05]`. Versus baseline SFT `ckpt-219` (85.3%) and compute-matched control `ctrl-v1` (83.3%), directional deltas are `+0.33 pp [-4.23, +4.38]` and `+2.29 pp [-1.33, +5.76]` (within 36-case CI); Offline GRPO `ckpt-279` tied SFT at 85.3% `[-2.4, +2.1]`.
- Held-out Colorado 306, answer hit: **28.1% → 72.98% ± 1.00%** (+44.9 pp). Failure taxonomy across 3 seeds (~41 misses / 153): ~47% are real verbatim quotes shorter than the 6-word floor, ~28% minor copy slips, only 2–3% false refusals, and 0–0.7% wrong passage citations.
- Held-out Colorado 306, refusal hit: **87.6% → 99.13% ± 0.38%** (+11.5 pp), **0.0%** detected invented authorities.
- Zero-shot OOD Federal/5-State + Adversarial transfer (60 items, 0% Colorado, evaluated on `cf-v1` seed 123 vs. base): **53.33% → 86.67%** (+33.34 pp; 80.0% answer hit, 93.3% refusal hit, 0.0% false refusal; 86.7% on both Federal/5-State 30 and Adversarial 30).
- Everyday chat regression (100 auto-scored factual/arithmetic/constraint items, `cf-v1` seed 123 vs. base): **87.0% (87/100) → 92.0% (92/100)** (+5.0 pp; factual 31/35, arithmetic 35/35, constraints 20/30 → 26/30 — no measured regression on these 100 items).

## How to reproduce

```bash
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/training/sft.py entry/recipes/inkling2-mini-grounded-3ep.yaml --seed=42 --report_to=none
```

1× H200 GPU; ~73 minutes for 3 epochs on the 4,219-row counterfactual-mixed dataset (seed 42: `train_runtime` 4,232 s, 72.5-minute Modal job). Full Modal, DGX Spark, and Colab instructions are in `entry/REPRODUCE.md`.

## What it builds on

- `thinkingmachines/Inkling-2-Mini` (base weights, rev `fcd43a42`)
- White Circle Halo framework (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`)
- Public-domain U.S. court opinions and federal/state statutory rules

## Limits

- Trained on Colorado appellate passages only (264 cases); zero-shot transfer to 60 unseen Federal/5-state and adversarial items rose from 53.33% to 86.67% (+33.34 pp), but broad multi-jurisdiction coverage is not exhaustively verified.
- Verbatim quoting verifies faithfulness to the provided passages, not whether a passage remains current good law. Not legal advice.
- On subtle single-clause removals, `checkpoint-219` still over-answers some unanswerable items (4/7 clean OOD evidence-removed refusals; raw 75-item Colorado stress slice also contains ~30–40% partial-edit label noise). Counterfactual minimal-pair SFT (`cf-v1`) vs. compute-matched control (`ctrl-v1`) is +2.29 pp on the 306 set with a 95% CI of [-1.33, +5.76], so its specific benefit is not established; on OOD-60, `ctrl-v1` scored 90.00%.

## Acknowledgment

- Rules read and accepted by: `@KeyArgo`, 2026-12-08
