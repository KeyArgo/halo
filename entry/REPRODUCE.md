# Complete End-to-End Replication Playbook (Modal, HuggingFace Jobs, 5× DGX Sparks, Colab & Any Linux GPU)

This playbook records **every single command** needed to reproduce our entire Halo `ft-inkling` pipeline from scratch — or port it to **any open-source model** (Qwen, Mistral, Llama, Gemma, DeepSeek, Inkling-2-Small, etc.) after the hackathon.

---

## −1. Quick Start: Score the Published Adapter (no training needed)
Everything used for the reported numbers is public. A clean copy of this repo plus these downloads reproduced the seed-42 Colorado score exactly (85.62%, all 306 outputs identical), and a fresh retrain from the public training file gave the same 306 outputs.

```bash
git clone -b ft-inkling-co https://github.com/KeyArgo/halo.git && cd halo
pip install -e . && pip install -r entry/state_sources/requirements.txt pytest huggingface_hub modal

# Public training set, eval sets, and the submitted LoRA adapter
hf download Inovin/colorado-quote-cite-sft train.jsonl --repo-type dataset --local-dir ./data
hf download Inovin/colorado-quote-cite-eval rows_test.jsonl ood_eval_60.jsonl general_prompts_100.jsonl ny_court_opinions_160.jsonl \
  --repo-type dataset --local-dir ./data
hf download Inovin/inkling2-mini-co-grounded-sft --local-dir ./adapter

# Put the adapter on the Modal volume, then generate and score (Colorado 306)
modal volume put halo-data ./adapter cf-v1-public
HALO_RUN_NAME=co306-public modal run entry/modal/eval_modal.py --run-name co306-public --rows ./data/rows_test.jsonl \
  --adapter cf-v1-public --out-dir ./eval_out/co306
python3 entry/colorado_data/check.py --style grounded --rows ./data/rows_test.jsonl --outputs ./eval_out/co306/cf-v1-public.jsonl
```

`eval_modal.py` merges the adapter into the base with `scripts/after_training/merge_peft_adapters.py` before generating. Load it that way everywhere: plain PEFT loading does not apply this adapter to `Inkling-2-Mini` correctly, and a hand-remapped PEFT load scored the NY statutes set at 56.7% instead of 75.0%.

The public `train.jsonl` is the final 4,219-row mix (`train_cf_v1.jsonl` below). To retrain, pass it as `--rows` in Option 1. Step 0.1 shows how that mix was built from our raw 3,419-row file, which is not published; the other step 0 commands run as written.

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
1. Upload `./data/train_cf_v1.jsonl` to a HuggingFace dataset repo (e.g., `<your-hf-user>/colorado-quote-cite-cf-sft`; ours is published as `Inovin/colorado-quote-cite-sft`).
2. Authenticate locally (`huggingface-cli login` or `export HF_TOKEN=...`).
3. Submit a single-H200/A100 HF Job using the Halo image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) running the exact same single-stage `scripts/training/sft.py` command above, pushing the saved adapter to your own model repo (ours: `Inovin/inkling2-mini-co-grounded-sft`).

---

## Option 4 — Google Colab Pro+ (A100 80 GB) or Any Cloud GPU (NVIDIA Brev / RunPod / Lambda)
*(Free Colab T4 16 GB is too small for `Inkling-2-Mini` bf16; use A100 80 GB or H100/H200.)*
```bash
git clone -b ft-inkling-co https://github.com/KeyArgo/halo.git && cd halo
pip install -e . && pip install -r entry/state_sources/requirements.txt pytest huggingface_hub modal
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

Colorado 306 failure taxonomy (`cf-v1`, 3 seeds, ~41 misses / 153 answer rows): ~47% are real verbatim quotes shorter than the 6-word floor, ~28% minor copy slips, 2–3% false refusals, and 0–0.7% wrong passage citations.

---

## 5b. New York Zero-Shot Evals (eval only, `cf-v1` seed 42)

The submitted checkpoint and training set are unchanged: Colorado appellate passages only. `HALO_JURISDICTION` defaults to `Colorado`, so Colorado prompts are byte-identical to the run that scored the 306-item set.

**NY Court of Appeals opinions (160 items, 80 answer / 80 refusal).** Same item recipe as Colorado (`items.py --style grounded`, teacher DeepSeek-V4.1-Flash), applied to 45 New York Court of Appeals opinions (2015–2017) from the Caselaw Access Project static bucket. The teacher is sampled, so a rebuild gives a similar but not identical set; the frozen scored file is `ny_court_opinions_160.jsonl` (sha256 `b588d5a57223c94c1bd2c3ddc5742108ab974b6b84a667efd58e18e5dbd6c51a`).

```bash
python -m entry.state_sources.cap_passages --state "New York" --reporters ny3d,ad3d \
  --seeds entry/colorado_data/keyword_seeds.txt --per-seed 2 --max-cases 45 --min-year 2005 --out ./out/NY
GEN_BASE_URL=... GEN_MODEL=DeepSeek-V4.1-Flash GEN_API_KEY=... HALO_JURISDICTION="New York" \
python -m entry.colorado_data.items --passages ./out/NY/passages.jsonl --split ./out/NY/split.json \
  --n 90 --refusal-ratio 1.0 --style grounded --out ./out/NY/
```

**NY statutes, hand-built (60 items, RPAPL/RPL/GOL/CPLR).** Deterministic and offline; every passage is a verbatim span of `entry/colorado_data/ny_ood/raw/` (sha256 `35d77f00373a4a87d9d3c10be00e55375fdeeeaf3fcae8b840c6cef9253a702d`).

```bash
python -m entry.colorado_data.ny_ood.build_ood_ny --out ./data/ood_ny60.jsonl
```

Run and score both sets exactly as above (same harness, `max_length=4096`, `max_new_tokens=600`, greedy), with base and `cf-v1/out/checkpoint-264`:

```bash
HALO_RUN_NAME=ny160 modal run entry/modal/eval_modal.py --run-name ny160 --rows ./data/ny_court_opinions_160.jsonl --adapter cf-v1/out/checkpoint-264 --out-dir ./eval_out/ny160
HALO_RUN_NAME=ny60  modal run entry/modal/eval_modal.py --run-name ny60  --rows ./data/ood_ny60.jsonl              --adapter cf-v1/out/checkpoint-264 --out-dir ./eval_out/ny60
python3 entry/colorado_data/check.py --style grounded --rows ./data/ny_court_opinions_160.jsonl --outputs ./eval_out/ny160/cf-v1_out_checkpoint-264.jsonl
```

Expected pass counts (base → `cf-v1`): opinions 89/160 → 126/160; statutes 32/60 → 45/60.

---

## 6. Porting to ANY Other Open Model (Qwen, Mistral, Llama, Gemma, DeepSeek)
Only **3 fields** in `entry/recipes/inkling2-mini-grounded-3ep.yaml` are Inkling-specific:
1. `model_name_or_path` → swap to any HuggingFace model ID (e.g., `Qwen/Qwen3-8B-Instruct`, `mistralai/Mistral-Small-...`).
2. `lora_target_modules` → swap to standard `["q_proj", "k_proj", "v_proj", "o_proj"]` (and `gate_proj/up_proj/down_proj` if desired).
3. `assistant_message_template` → match the target model's chat template (and drop the Inkling-only `ASSISTANT_HEADER` at inference).

Everything else — datasets, `counterfactual_sft.py`, `check.py`, `contamination_audit.py`, `audit_train_sample.py`, `build_ood_eval.py`, `build_adversarial_ood.py`, and `build_general_100.py` — is **100% model-agnostic pure Python**.
