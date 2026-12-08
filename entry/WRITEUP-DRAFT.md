# Quote It or Refuse It: Grounded Legal Passage Reading & Abstention for Inkling-2-Mini

**Team lead:** `@KeyArgo` · **Track:** `ft-inkling` (Best-Use: `modal`) · **Base model:** `thinkingmachines/Inkling-2-Mini` (rev `fcd43a42`)

---

## 1. What We Did and Why

Legal assistants fail most dangerously when they produce fluent, confident answers backed by fabricated citations or passages that do not actually state the claimed rule. We post-trained `thinkingmachines/Inkling-2-Mini` using Halo so that the model:

1. **Answers in plain English with practical next steps** when the provided passages contain the answer, quoting every legal claim **verbatim in double quotes** and citing its passage index (`[n]`).
2. **Refuses cleanly** (`The provided passages do not answer this question.`) whenever the provided passages lack the decisive fact — without naming any outside case, statute, or rule.
3. **Preserves everyday general-chat capability** (no catastrophic forgetting) and **transfers zero-shot to unseen jurisdictions** (Federal rules and 5 non-Colorado states).

Every training row and evaluation output is checked by a deterministic, zero-LLM-judge verifier (`entry/colorado_data/check.py --style grounded`), making the entire benchmark mechanically reproducible.

---

## 2. Headline Results

All runs use greedy decoding (`do_sample=False`, `max_new_tokens=600`), single-node Modal H200 GPUs, and pinned base revision `fcd43a42`.

| Benchmark | Base `Inkling-2-Mini` | Prompt-Only (Base) | **SFT `checkpoint-219`** | Offline GRPO `checkpoint-279` | Control `ctrl-v1` | Counterfactual `cf-v1` |
|---|---:|---:|---:|---:|---:|---:|
| **Colorado Held-Out (306, 36 unseen cases)** | 57.8% | 61.4% | 85.3% *(+27.5 pp)* | 85.3% *(tie; 95% CI −2.4 to +2.1 pp)* | 83.3% | **86.06% ± 0.50%** *(3 seeds: 85.62 / 85.95 / 86.60%; +28.3 pp vs base, +2.7 pp vs control)* |
| ↳ *Answer hit (153)* | 28.1% | 22.9% | 71.2% | 71.2% | 68.0% | **72.98% ± 1.00%** |
| ↳ *Refusal hit (153)* | 87.6% | 100.0% | **99.3%** | **99.3%** | 98.7% | **99.13% ± 0.38%** |
| **OOD Federal/5-State + Adversarial (60, 0% CO)** | 53.33% | — | 80.0% *(30-item)* | — | 90.0% *(30-item)* | **86.67%** *(s123: +33.3 pp vs base; 0% false ref)* |
| ↳ *OOD Answer / Refusal (30 / 30)* | 50.0% / 56.7% | — | 80.0% / 80.0% | — | 86.7% / 93.3% | **80.0% / 93.3%** *(86.7% on both Fed/5-State & Adversarial)* |
| **General-Chat Intelligence (100 auto)** | 87.0% (87/100) | — | 90.0% *(27/30)* | 93.3% *(28/30)* | 90.0% *(27/30)* | **92.0% (92/100)** *(+5.0 pp vs base; math 35/35, constraints 26/30)* |

### Key Scientific Takeaways & Statistical Uncertainty (36-Case-Clustered 95% CIs, `B = 5,000`)
- **Post-training beats prompting massively and reliably:** On pre-registered seed 42, `cf-v1` beats Base by **+27.78 pp** (`95% CI [+23.36, +32.24]`) and Prompt-Only by **+24.18 pp** (`95% CI [+17.78, +30.05]`), holding tightly across all 3 independent training seeds (**86.06% ± 0.50% SD**: seed 42 = 85.62%, seed 7 = 85.95%, seed 123 = 86.60%).
- **Honest attribution on counterfactuals & GRPO:** Versus baseline SFT `checkpoint-219` (85.3%) and our 1-seed compute-matched control `ctrl-v1` (83.3%), seed 42's directional gains (`+0.33 pp [-4.23, +4.38]` and `+2.29 pp [-1.33, +5.76]`) overlap zero under 36-case clustering — so our primary claim is **single-stage LoRA SFT vs. base/prompting**, not a statistically decisive win over ordinary SFT. Offline GRPO (`checkpoint-279`, 85.3%, CI `[-2.4, +2.1]`) is reported transparently as a tie/negative result.
- **Failure Taxonomy of the ~27% Answer Misses (153 answerable items, seeds 42 / 7 / 123):**
  - Short verbatim quote only (`<6 words` checker floor): **19 / 20 / 19** (~47% of misses)
  - Minor verbatim copy slip: **13 / 11 / 11** (~28% of misses)
  - Short quote + copy slip: **3 / 5 / 3** (~9%)
  - False refusal: **5 / 4 / 3** (2.0–3.3%)
  - Wrong passage citation: **1 / 0 / 0** (0.0–0.7%)
  - *Takeaway:* Nearly half of all answer misses are real verbatim quotes that fell 1–3 words short of the 6-word mechanical floor, not legal misunderstanding.
- **Zero-shot OOD transfer & everyday chat retention:** On 60 unseen Federal/5-state + adversarial items (`ood_eval_60.jsonl`), `cf-v1` (seed 123) jumped from **53.33% → 86.67%** (+33.34 pp, 0.0% false refusals). On 100 auto-scored factual, arithmetic, and constraint prompts (`general_prompts_100.jsonl`), `cf-v1` (seed 123) scored **92/100** vs. base **87/100** (arithmetic 35/35, constraints 20/30 → 26/30; note this checks lightweight general capability, not coding or long-horizon reasoning).

---

## 3. Data Provenance, Contamination Audit & 100-Row Quality Audit

### Provenance (SHA-256)
- **`train.jsonl` (baseline SFT):** 3,419 rows across 264 Colorado cases (1,717 answer / 1,702 refusal), SHA-256 `755b5ac8d43192041b51ce4f62d79e958759dd567836f198f7457d8feb5d6352`.
- **`train_cf_v1.jsonl` (counterfactual SFT):** 4,219 rows (3,419 original + 400 same-case ablation refusals + 400 shuffled hard positives built strictly from training cases via `entry/colorado_data/counterfactual_sft.py`), SHA-256 `55bc1dc6e08903c1c72fb8702c60f2df506357d84b91bfe223b2ebad08dfff81`.
- **`rows_test.jsonl` (Colorado 306 holdout):** 306 rows across 36 disjoint Colorado cases (153 answer / 153 refusal), SHA-256 `b4e45c1199199f300955fca5743a0da7b790f7dbbaa08837bacd798beade0a29`.
- **`ood_eval_30.jsonl` (OOD Federal + 5-State sealed eval):** 30 rows across 15 Federal/CA/TX/NY/WA/FL rules (15 answer / 8 same-jurisdiction refusal / 7 evidence-removed refusal), built by `entry/colorado_data/build_ood_eval.py`.

### Zero-Leakage Contamination Audit (`entry/colorado_data/contamination_audit.py`)
Verified across `holdout_306`, `stress_439`, and `ood_30` against both `train.jsonl` and `train_cf_v1.jsonl`:
- **Case-ID overlap:** `0`
- **Passage-header overlap:** `0`
- **Exact normalized question / passage overlap:** `0 / 0`
- **Near-duplicate shingle overlap** (5-gram questions ≥ 0.6, 8-gram passages ≥ 0.5): `0 / 0`

### 100-Row Random Training Audit (`entry/colorado_data/audit_train_sample.py`, seed 42)
- `train.jsonl`: **100 / 100 (100.0%) PASS** under strict grounded quote-and-cite / refusal verification.
- `train_cf_v1.jsonl`: **100 / 100 (100.0%) PASS** (85 original, 10 `cf_hard_positive`, 5 `cf_same_case_ablation`).

---

## 4. Method & Counterfactual Hypothesis

- **Architecture & Recipe:** Single-stage LoRA SFT (`r=16, alpha=32`, `lora_dropout=0.0`, text-tower attention `q/k/v/o_proj` and `relative_position_bias`), `packing=true`, `max_length=4096`, cosine LR `2e-4`, 3 epochs (`entry/recipes/inkling2-mini-grounded-3ep.yaml`).
- **Inkling-2-Mini Loading Requirement:** LoRA adapters cannot be loaded directly via PEFT because module names differ from raw `transformers` names; all evaluations merge via `scripts/after_training/merge_peft_adapters.py` and load `Inkling2LoopForCausalLM` with `ASSISTANT_HEADER = "<|message_model|><|content_text|>"`.
- **Counterfactual Minimal-Pair SFT (`cf-v1` vs. Compute-Matched Control `ctrl-v1`):** Auditing the 75-item `minimal_edit_remove` Colorado stress slice revealed two findings: (1) ~30–40% of those stress edits left answerable text intact (label noise), and (2) on genuinely unanswerable removals, `checkpoint-219` still sometimes latches onto nearby on-topic sentences. To fix this cleanly without warm-starting or leaking holdout data, `counterfactual_sft.py` builds 400 same-case length-matched ablation refusals + 400 passage-dropped/shuffled hard positives strictly from training cases, and pairs it with a compute-matched 4,219-row control (`ctrl-v1`) trained from base under identical hyperparameters.

---

## 5. How to Reproduce

See `entry/REPRODUCE.md` for full single-command instructions on **Modal H200**, **local DGX Sparks**, and **Google Colab A100**.

```bash
# Single-stage SFT from pinned base
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/training/sft.py entry/recipes/inkling2-mini-grounded-3ep.yaml \
  --seed=42 --report_to=none

# Merge adapter and score
python scripts/after_training/merge_peft_adapters.py \
  --adapter_dir <checkpoint_dir> --output_dir <merged_dir>
python3 entry/colorado_data/check.py --style grounded \
  --rows rows_test.jsonl --outputs outputs.jsonl
```

---

## 6. Platforms Used & Third-Party Materials

- **Modal:** Single-node H200 GPUs (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) for SFT training, offline GRPO ablation, adapter merging, greedy evaluations, and a capped H100 evaluation endpoint.
- **Local compute (DGX Sparks & TITAN):** Data generation, contamination auditing, 100-row training audit, and unit testing (no cloud GPU cost).
- **Third-party materials:** `thinkingmachines/Inkling-2-Mini`, White Circle Halo framework, public-domain U.S. court opinions and statutory rules.

---

## 7. Limitations

1. **Not legal advice:** Grounded quoting proves faithfulness to the supplied passages, not that a passage is current or complete law.
2. **Evidence-removed sensitivity:** Subtle single-clause deletions remain harder than whole-passage swaps; final promotion of `cf-v1` vs. `checkpoint-219` is governed by our strict Dec 10 multi-metric gate.
3. **Training domain:** Training cases come from Colorado appellate opinions (264 cases); broader multi-state evaluation beyond our 30-item OOD Federal/5-state pack remains future work.
