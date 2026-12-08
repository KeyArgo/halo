# ft-inkling plan: what Halo needs from us

Notes from reading this checkout (competition/submission.yaml, examples/, agent-docs/models/inkling2.md,
human-docs/training-methods/offline-grpo.md). Draft, not yet tried on a GPU.

## What the judges run

- `finetune.eval_command`: ONE command that scores a model. It runs on the base model and on ours, 3 seeds.
- The 30-minute rerun budget excludes retraining and model evaluation. The training run itself can be longer.
- The rerun has no tokens and installs nothing. The model, adapter, eval data and training data must be
  public on Hugging Face by the final submission.
- Also required: an X post about the fine-tune (`finetune.post`, the owner posts it), a writeup on an
  HF Space or Lovable, and `final_review: true` on the last commit of the public fork's branch.
- Trajectories are optional for ft-*, but needed for "Best projects overall".

## SFT (step 1)

Start from `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml` and change only:
- `dataset:` our HF dataset (rows are already `{"messages": [system, user, assistant]}`)
- `max_length: 4096` (our rows are about 1.5k tokens; the shipped 8192 also works)
- `output_dir`, `eval_steps`

Cost estimate (shipped header: about 50 s per step of 16 packed 8k rows on one H200):
2,000 rows × ~1.5k tokens ≈ 3M tokens ≈ 23 steps ≈ 20 min of training, plus model load (52.8 GB bf16).
That is a few dollars per run on Modal, so 3 seeds are cheap.

## Eval

Serve the base model, then the base plus our adapter, and score the replies with check.py / verify.py.
- The adapter must first be converted: `halo run export-engine-adapter --adapter_dir <ckpt> --output_dir <dir>`.
- Inkling 2 serves only on the `halo:vllm-0.1.dev25249` image (`make build-vllm-inkling2`).
  The FAQ says to stay on the 1.3.0 vLLM image; confirm this is the one it means.
- Open question: whether one command can serve and score inside the rerun. Pujan's trial scripts may already do this.

## RL (optional step 2, aimed at Best use of White Circle)

Offline GRPO needs no inference server, and the head transform supports Inkling 2:
1. Sample 4–8 answers per prompt from the SFT checkpoint.
2. Score them. The reward is the deterministic checker (quote in cited passage, refusal when the evidence is gone).
   Halo has native White Circle reward terms: `halo run score-offline-grpo <yaml> --input rows.jsonl --output scored.jsonl`
   with `WHITECIRCLE_API_KEY`. The cost is $0.0025 per check, so 1k prompts × 8 answers ≈ $20.
3. `halo launch grpo/offline <yaml>`. There is no Inkling example yet; adapt one from `examples/grpo/offline/`.
The FAQ says a single-turn generator scored by White Circle in offline GRPO qualifies for that partner prize.

## Open questions for the team

- Pujan's eval harness: reuse it, or write ours?
- Whose Modal workspace runs training? Only Modal credits pool.
- The refusal string and system prompt must match verify.py exactly. Ours are set by env vars in colorado_data.
