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
- Held-out Colorado 306, answer hit: **28.1% → 72.98% ± 1.00%** (+44.9 pp).
- Held-out Colorado 306, refusal hit: **87.6% → 99.13% ± 0.38%** (+11.5 pp), **0.0%** detected invented authorities.
- Reference floor: a model that refuses every item scores **50.0%** on this pair-balanced metric (0% answer hit, 100% refusal hit), so refusing more cannot raise the score; the gain comes from answering correctly.
- Zero-shot OOD Federal/5-State + Adversarial transfer (60 items, 0% Colorado, evaluated on `cf-v1` seed 123 vs. base): **53.33% → 86.67%** (+33.34 pp; 80.0% answer hit, 93.3% refusal hit, 0.0% false refusal; 86.7% on both Federal/5-State 30 and Adversarial 30).
- Zero-shot **New York** (no New York data in training; same harness and `check.py --style grounded`; `cf-v1` seed 42 vs. base). Court of Appeals opinions, same recipe as Colorado, 160 items (80 answer / 80 refusal): **55.625% → 78.75%** (invented authorities **11.25% → 0%**, refusal hit **93.75% → 100%**, answer hit **17.5% → 57.5%**). Hand-built statutes (RPAPL, RPL, GOL, CPLR), 60 items: **53.33% → 75.0%**, invented authorities **0%**.
- Everyday chat regression (100 auto-scored factual/arithmetic/constraint items, `cf-v1` seed 123 vs. base): **87.0% (87/100) → 92.0% (92/100)** (+5.0 pp; factual 31/35, arithmetic 35/35, constraints 20/30 → 26/30 — no measured regression on these 100 items).

## How to reproduce

```bash
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/training/sft.py entry/recipes/inkling2-mini-grounded-3ep.yaml --seed=42 --report_to=none
```

1× H200 GPU; ~73 minutes for 3 epochs on the 4,219-row counterfactual-mixed dataset (seed 42: `train_runtime` 4,232 s, 72.5-minute Modal job). Full Modal, DGX Spark, and Colab instructions are in `entry/REPRODUCE.md`; its Quick Start scores the published adapter without training.

Clean-copy check (2026-12-10): from a fresh clone and only the public Hugging Face files, the published adapter scored **85.62%** on Colorado 306 with all 306 outputs word-for-word identical to our seed-42 run, and a fresh seed-42 retrain from the public `train.jsonl` (264 steps, 1× H200) reproduced the same 306 outputs. The published adapter and training file match the scored checkpoint and training mix byte for byte (sha256). An overlap audit (`contamination_audit.py`: case IDs, passage headers, exact and near-duplicate questions and passages) finds **0** overlap between the training set and each test set (Colorado 306, OOD 60, NY opinions 160, NY statutes 60).

## What it builds on

- `thinkingmachines/Inkling-2-Mini` (base weights, rev `fcd43a42`)
- White Circle Halo framework (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`)
- Public-domain U.S. court opinions and federal/state statutory rules

## Platforms used

- **Modal:** single-node H200 GPUs (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) for 3-seed LoRA SFT (seed 42: 72.5-minute job; seeds 7 and 123 about 1h51m each), the compute-matched control, the offline GRPO ablation, adapter merging, all greedy evaluations, and the clean-copy retrain and rescore.
- **OpenRouter:** zero-shot frontier comparison on the 60 OOD items: 600 calls across 10 runs (~$8.15 of the $15 Halo OpenRouter credit, 0 API errors) — 6 base-prompt runs across 5 frontier models plus a 4-flagship rules-stated ablation (GPT-6.2 Astra 98.3%, Grok 4.7 96.7%, Fable 5.2 88.3%, Gemini 4 Argon 78.3%) scored with the same deterministic checker, isolating what post-training bakes into weights vs. explicit prompt rules.
- **Local compute:** contamination audit, training-row audit, bootstrap CIs, and unit tests.

## Limits

- Trained on Colorado appellate passages only (264 cases). Measured zero-shot sets are the Federal/5-state and adversarial 60 and the New York sets above; coverage beyond those sets is not verified.
- Verbatim quoting verifies faithfulness to the provided passages, not whether a passage remains current good law. Not legal advice.
- On subtle single-clause removals, `checkpoint-219` still over-answers some unanswerable items (4/7 clean OOD evidence-removed refusals; raw 75-item Colorado stress slice also contains ~30–40% partial-edit label noise). Counterfactual minimal-pair SFT (`cf-v1`) vs. compute-matched control (`ctrl-v1`) is +2.29 pp on the 306 set with a 95% CI of [-1.33, +5.76], so its specific benefit is not established; on OOD-60, `ctrl-v1` scored 90.00%. On the New York statute set, `cf-v1` correctly refuses 3 of 14 items whose decisive fact was rewritten into vague wording.

## Acknowledgment

- Rules read and accepted by: `@KeyArgo`, 2026-12-08
