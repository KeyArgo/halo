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

Measured on 1× H200 (Modal, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`), `thinkingmachines/Inkling-2-Mini` (`fcd43a42`), `max_length=4096`, `max_new_tokens=600`, greedy decoding (`do_sample=False`), seed `42` *(3-seed confirmation + `cf-v1` / `ctrl-v1` ablation pending before `final_review: true`)*:

- Held-out Colorado 306 (36 unseen cases), pair-balanced: **57.8% (base) → 85.3% (SFT `checkpoint-219`, +27.5 pp)**; Prompt-Only baseline: **61.4%**; Offline GRPO (`checkpoint-279`): **85.3%** (tie, 95% CI −2.4 to +2.1 pp — reported as honest negative result).
- Held-out Colorado 306, answer hit: **28.1% → 71.2%** (+43.1 pp).
- Held-out Colorado 306, refusal hit: **87.6% → 99.3%** (+11.7 pp).
- Zero-shot OOD Federal + 5-State transfer (30 items, 0% Colorado): **53.3% → 80.0%** (+26.7 pp; same-jurisdiction refusal **100.0%**, clean evidence-removed refusal **14.3% → 57.1%**).
- General-chat regression (30 auto-scored items): **83.3% (25/30) → 90.0% (27/30)** (+6.7 pp, zero catastrophic forgetting).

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
