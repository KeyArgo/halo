# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini` (base revision `fcd43a42`)
- Best-use tracks: `modal`
- Team lead: `@KeyArgo`
- Branch of the public fork that holds the final code: `main` *(to be confirmed at final push)*

## What changed and why

Legal Q&A assistants often hallucinate plausible-sounding rules or cite passages that do not support their claims. Using Halo, we post-trained `thinkingmachines/Inkling-2-Mini` with single-stage LoRA SFT on case-disjoint Colorado appellate passages so that every legal claim must quote the supporting passage verbatim in double quotes with its bracketed citation `[n]`, and when the provided passages do not answer the question the model must refuse cleanly (`The provided passages do not answer this question.`) without naming any external authority. Because grounding is verified mechanically by our deterministic checker (`entry/colorado_data/check.py`), every training row and evaluation result is reproducible without an LLM judge.

## Result

Measured on 1× H200 (Modal, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`), `thinkingmachines/Inkling-2-Mini` (`fcd43a42`), `max_length=4096`, `max_new_tokens=600`, greedy decoding (`do_sample=False`), **3 independent training seeds (`42`, `7`, `123`)**:

- Held-out Colorado 306 (36 unseen cases), pair-balanced: **57.8% (base) → 86.06% ± 0.50% (Counterfactual SFT `cf-v1`, +28.3 pp)** across seeds `42` (85.62%), `7` (85.95%), `123` (86.60%). Prompt-Only baseline: **61.4%**; Baseline SFT `checkpoint-219`: **85.3%**; Offline GRPO `checkpoint-279`: **85.3%** (tie, 95% CI −2.4 to +2.1 pp); Compute-Matched Control `ctrl-v1`: **83.3%** (`cf-v1` beats control by **+2.7 pp** across all 3 seeds).
- Held-out Colorado 306, answer hit: **28.1% → 72.98% ± 1.00%** (+44.9 pp).
- Held-out Colorado 306, refusal hit: **87.6% → 99.13% ± 0.38%** (+11.5 pp), **0.0%** invented authorities.
- Zero-shot OOD Federal/5-State + Adversarial transfer (60 items, 0% Colorado): **53.33% → 86.67%** (+33.34 pp; 80.0% answer hit, 93.3% refusal hit, 0.0% false refusal; identical 86.7% on both Federal/5-State 30 and Adversarial 30).
- General-chat intelligence regression (100 auto-scored items): **87.0% (87/100) → 92.0% (92/100)** (+5.0 pp; factual 31/35, arithmetic 35/35, constraints 20/30 → 26/30 — zero catastrophic forgetting).

## How to reproduce

```bash
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/training/sft.py entry/recipes/inkling2-mini-grounded-3ep.yaml --seed=42 --report_to=none
```

1× H200 GPU; ~25–30 minutes for 3 epochs on 3,419 rows (or ~110 minutes on 4,219 counterfactual-mixed rows). Full Modal, DGX Spark, and Colab instructions are in `entry/REPRODUCE.md`.

## What it builds on

- `thinkingmachines/Inkling-2-Mini` (base weights, rev `fcd43a42`)
- White Circle Halo framework (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`)
- Public-domain U.S. court opinions and federal/state statutory rules

## Limits

- Trained on Colorado appellate passages only (264 cases); while OOD transfer to 30 Federal/5-state statutory items jumped +26.7 pp, broad multi-jurisdiction coverage is not exhaustively verified.
- Verbatim quoting verifies faithfulness to the provided passages, not whether a passage remains current good law. Not legal advice.
- On subtle single-clause removals, `checkpoint-219` still over-answers some unanswerable items (4/7 clean OOD evidence-removed refusals; raw 75-item Colorado stress slice also contains ~30–40% partial-edit label noise). Counterfactual minimal-pair SFT (`cf-v1`) vs. compute-matched control (`ctrl-v1`) is under evaluation.

## Acknowledgment

- Rules read and accepted by: `@KeyArgo`, 2026-12-08
