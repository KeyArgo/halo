# Complete End-to-End Replication Playbook (Modal, HuggingFace Jobs, 5× DGX Sparks, Colab & Any Linux GPU)

This playbook records **every single command** needed to reproduce our entire Halo `ft-inkling` pipeline from scratch — or port it to **any open-source model** (Qwen, Mistral, Llama, Gemma, DeepSeek, Inkling-2-Small, etc.) after the hackathon.

---

## 0. One-Time Data, Eval & Audit Build (CPU, ~10 seconds)
Run from the repo root (`halo-private/` or `halo/`):
```bash
# 1. Build Counterfactual SFT mix (4,219 rows: 3,419 orig + 400 same-case ablations + 400 hard positives)
#    plus Compute-Matched Control (4,219 rows), hard-blocking any eval case overlap
python3 -m entry.colorado_data.counterfactual_sft \
  --train ./data/train.jsonl \
  --out ./data/train_cf_v1.jsonl \
  --control-out ./data/train_ctrl_v1.jsonl \
  --forbidden-eval ./data/rows_test.jsonl \
  --max-per-type 400 --seed 42

# 2. Build 30-item OOD Federal/5-State eval + 60-item Adversarial OOD eval (adds prompt injection, scope & deadline traps)
python3 -m entry.colorado_data.build_ood_eval --out ./data/ood_eval_30.jsonl
python3 -m entry.colorado_data.build_adversarial_ood \
  --out ./data/ood_eval_60.jsonl --combine-with ./data/ood_eval_30.jsonl

# 3. Build 100-item auto-scored General-Chat regression suite (35 factual + 35 arithmetic + 30 constraints)
python3 -m entry.colorado_data.build_general_100 \
  --out ./data/general_rows_100.jsonl --prompts-out ./data/general_prompts_100.jsonl

# 4. Run 0/0/0 contamination audit + SHA-256 provenance manifest
python3 -m entry.colorado_data.contamination_audit \
  --train ./data/train_cf_v1.jsonl \
  --eval holdout_306=./data/rows_test.jsonl \
  --eval ood_60=./data/ood_eval_60.jsonl \
  --out ./reports/contamination.json

# 5. Run 100-row random training quality audit (mirroring judge review)
python3 -m entry.colorado_data.audit_train_sample \
  --train ./data/train_cf_v1.jsonl --n 100 --seed 42 \
  --out ./reports/audit_100.json

# 6. Run stdlib unit tests
pytest -q entry/colorado_data/tests/test_general_check.py entry/colorado_data/tests/test_counterfactual_sft.py
```

---

## Option 1 — Modal H200 (Competition & Fast Cloud Runs)
Use `--detach` so training survives any local disconnect; use unique `HALO_RUN_NAME` per run so parallel jobs never cancel each other.

```bash
# Train 3-seed confirmation (seeds 42, 7, 123 — ~1h45m each on 1x H200)
HALO_RUN_NAME=cf-v1      modal run --detach entry/modal/train_modal.py --run-name cf-v1      --rows ./data/train_cf_v1.jsonl --recipe entry/recipes/inkling2-mini-grounded-3ep.yaml --seed 42
HALO_RUN_NAME=cf-v1-s7   modal run --detach entry/modal/train_modal.py --run-name cf-v1-s7   --rows ./data/train_cf_v1.jsonl --recipe entry/recipes/inkling2-mini-grounded-3ep.yaml --seed 7
HALO_RUN_NAME=cf-v1-s123 modal run --detach entry/modal/train_modal.py --run-name cf-v1-s123 --rows ./data/train_cf_v1.jsonl --recipe entry/recipes/inkling2-mini-grounded-3ep.yaml --seed 123

# Resume if interrupted (example from checkpoint-95)
HALO_RUN_NAME=cf-v1 modal run --detach entry/modal/train_modal.py \
  --run-name cf-v1 --rows ./data/train_cf_v1.jsonl \
  --recipe entry/recipes/inkling2-mini-grounded-3ep.yaml --seed 42 \
  --resume-from cf-v1/out/checkpoint-95

# Evaluate on Colorado 306, OOD 60, and General-Chat 100
# Note: run ONE eval per checkpoint first so merge_peft_adapters.py commits <ckpt>-merged cleanly once.
HALO_RUN_NAME=ood60-cf264   modal run entry/modal/eval_modal.py --run-name ood60-cf264   --rows ./data/ood_eval_60.jsonl      --adapter cf-v1/out/checkpoint-264 --out-dir ./eval_out/ood60   --skip-base
HALO_RUN_NAME=eval306-cf264 modal run entry/modal/eval_modal.py --run-name eval306-cf264 --rows ./data/rows_test.jsonl        --adapter cf-v1/out/checkpoint-264 --out-dir ./eval_out/co306   --skip-base
HALO_RUN_NAME=gen100-cf264  modal run entry/modal/eval_modal.py --run-name gen100-cf264  --rows ./data/general_rows_100.jsonl --adapter cf-v1/out/checkpoint-264 --out-dir ./eval_out/gen100  --skip-base
```

---

## Option 2 — Local 5× DGX Sparks (128 GB Unified Memory Each, $0 Cloud Cost)
Each DGX Spark fits `Inkling-2-Mini` LoRA SFT (`r=16`, `bf16`, gradient checkpointing) on a single machine. With 5 Sparks, run 3 seeds + control + evals in parallel with zero cloud spend:

```bash
# On Spark 1 (seed 42), Spark 2 (seed 7), Spark 3 (seed 123), Spark 4 (control):
# Point `dataset` in entry/recipes/inkling2-mini-grounded-3ep.yaml to ./data/train_cf_v1.jsonl
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/training/sft.py entry/recipes/inkling2-mini-grounded-3ep.yaml \
  --seed=42 --report_to=none

# Merge adapter (REQUIRED for Inkling-2-Mini before inference)
python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir ./checkpoints/inkling2-mini-co-quote-cite/checkpoint-264 \
  --output_dir ./checkpoints/cf-v1-merged
```

---

## Option 3 — HuggingFace Jobs (Uses Your 150 HF Compute Credits)
1. Upload `./data/train_cf_v1.jsonl` to a HuggingFace dataset repo (e.g., `KeyArgo/colorado-quote-cite-cf-sft`).
2. Authenticate locally (`huggingface-cli login` or `export HF_TOKEN=...`).
3. Submit a single-H200/A100 HF Job using the Halo image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) running the exact same single-stage `scripts/training/sft.py` command above, pushing the saved adapter to `KeyArgo/inkling2-mini-co-grounded-sft`.

---

## Option 4 — Google Colab Pro+ (A100 80 GB) or Any Cloud GPU (NVIDIA Brev / RunPod / Lambda)
*(Free Colab T4 16 GB is too small for `Inkling-2-Mini` bf16; use A100 80 GB or H100/H200.)*
```bash
git clone https://github.com/KeyArgo/halo.git && cd halo
pip install -e .
# Run Step 0 (data/audits) -> Step 2 (sft.py + merge_peft_adapters.py) -> Step 5 (scoring below)
# On Colab, set output_dir to /content/drive/MyDrive/halo-out/cf-v1 so checkpoints persist.
```

---

## 5. Local Mechanical Scoring (Zero LLM Judge, Works Everywhere)
```bash
# Score Colorado 306 or OOD 60
python3 entry/colorado_data/check.py --style grounded \
  --rows ./data/rows_test.jsonl --outputs ./eval_out/co306/cf-v1_out_checkpoint-264.jsonl

# Score General-Chat 100 (or 50)
python3 entry/colorado_data/general_check.py score \
  --prompts ./data/general_prompts_100.jsonl \
  --outputs ./eval_out/gen100/base.jsonl \
  --outputs ./eval_out/gen100/cf-v1_out_checkpoint-264.jsonl
```

---

## 6. Porting to ANY Other Open Model (Qwen, Mistral, Llama, Gemma, DeepSeek)
Only **3 fields** in `entry/recipes/inkling2-mini-grounded-3ep.yaml` are Inkling-specific:
1. `model_name_or_path` → swap to any HuggingFace model ID (e.g., `Qwen/Qwen3-8B-Instruct`, `mistralai/Mistral-Small-...`).
2. `lora_target_modules` → swap to standard `["q_proj", "k_proj", "v_proj", "o_proj"]` (and `gate_proj/up_proj/down_proj` if desired).
3. `assistant_message_template` → match the target model's chat template (and drop the Inkling-only `ASSISTANT_HEADER` at inference).

Everything else — datasets, `counterfactual_sft.py`, `check.py`, `contamination_audit.py`, `audit_train_sample.py`, `build_ood_eval.py`, `build_adversarial_ood.py`, and `build_general_100.py` — is **100% model-agnostic pure Python**.
