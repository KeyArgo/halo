# Model Card — Grounded Legal Quote-and-Cite / Refusal `Inkling-2-Mini`

- **Track:** `ft-inkling` (Halo Post-Training Competition)
- **Team lead:** `@KeyArgo`
- **Base model:** `thinkingmachines/Inkling-2-Mini` (pinned revision `fcd43a42`)
- **Method:** Single-stage LoRA SFT (`r=16, alpha=32`, text-tower attention modules, 3 epochs, cosine LR `2e-4`, `packing=true`, `max_length=4096`)
- **Compute:** Modal single-node H200 GPUs (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`)

## Intended Use
Answer legal research questions strictly from user-supplied court or statutory passages:
- Explain in plain English with practical next steps.
- Quote supporting text **verbatim in double quotes** and cite the passage index (`[n]`).
- **Refuse cleanly** (`The provided passages do not answer this question.`) whenever the supplied passages lack the decisive fact — without inventing any outside case, statute, or rule.

## Out-of-Scope Uses & Limitations
- **Not legal advice:** Outputs are passage-grounded reading aids, not representation by an attorney.
- **Closed-book reliance:** The model is trained to refuse when evidence is absent from the provided passages; it is not designed as an open-book legal encyclopedia.
- **Training domain:** Training passages are Colorado appellate opinions (`264` cases). Out-of-distribution transfer was verified on 30 Federal + 5-state statutory/rule items (`53.3% → 80.0%`), but broader jurisdictional coverage has not been exhaustively tested.
- **Evidence-removed stress behavior:** On subtle single-clause removals (`minimal_edit_remove`), baseline SFT (`checkpoint-219`) still over-answers some genuinely unanswerable items (4/7 clean OOD evidence-removed refusals; raw 75-item Colorado stress slice also contains ~30–40% partial-edit label noise). Counterfactual minimal-pair SFT (`cf-v1`) vs. compute-matched control (`ctrl-v1`) is being evaluated against our Dec 10 promotion gate.

## Measured Results (Greedy Decoding, `max_new_tokens=600`)

| Benchmark | Base `Inkling-2-Mini` | Prompt-Only (Base) | SFT `checkpoint-219` | Offline GRPO `checkpoint-279` | Control `ctrl-v1` | Counterfactual `cf-v1` |
|---|---:|---:|---:|---:|---:|---:|
| **Colorado Held-Out (306, 36 unseen cases)** | 57.8% | 61.4% | 85.3% *(71.2% ans / 99.3% ref)* | 85.3% *(tie; 95% CI −2.4 to +2.1 pp)* | 83.3% *(68.0% ans / 98.7% ref)* | **86.06% ± 0.50%** *(3 seeds: 85.62 / 85.95 / 86.60%; +2.7 pp vs control)* |
| **OOD Federal + 5-State (30, 0% CO)** | 53.3% | — | 80.0% *(80.0% ans / 80.0% ref)* | — | **90.0%** *(86.7% ans / 93.3% ref)* | 80.0% *(ep 3)* / **90.0%** *(ep 1.1 ckpt-95)* |
| ↳ *OOD Same-Jurisdiction Refusal (8)* | 87.5% | — | **100.0%** | — | **100.0%** | **100.0%** |
| ↳ *OOD Clean Evidence-Removed (7)* | 14.3% | — | 57.1% | — | **85.7%** | 57.1% *(ep 3)* / **85.7%** *(ep 1.1)* |
| **General-Chat Regression (30 auto)** | 83.3% (25/30) | — | **90.0% (27/30)** | 93.3% (28/30) | **90.0% (27/30)** | **90.0% (27/30)** |

## Data Provenance & Contamination Audit
- **Training set (`train.jsonl`):** 3,419 rows across 264 Colorado cases (1,717 answer / 1,702 refusal), SHA-256 `755b5ac8d43192041b51ce4f62d79e958759dd567836f198f7457d8feb5d6352`.
- **Counterfactual mix (`train_cf_v1.jsonl`):** 4,219 rows (3,419 original + 400 same-case ablations + 400 hard positives built strictly from training cases), SHA-256 `55bc1dc6e08903c1c72fb8702c60f2df506357d84b91bfe223b2ebad08dfff81`.
- **Contamination check (`entry/colorado_data/contamination_audit.py`):** **0** case-ID overlap, **0** passage-header overlap, **0** exact question/passage overlap, and **0** shingle near-duplicates (`5-gram >= 0.6` questions, `8-gram >= 0.5` passages) against `holdout_306`, `stress_439`, and `ood_30`.
- **Random 100-row training audit (`entry/colorado_data/audit_train_sample.py`, seed 42):** **100/100 (100.0%) PASS** under strict grounded quote-and-cite / refusal verification on both `train.jsonl` and `train_cf_v1.jsonl`.
