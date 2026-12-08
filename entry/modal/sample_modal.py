"""Modal sampling: draw k answers per prompt from the base model and/or a trained
adapter, for offline GRPO.

Usage (from the repo root):
  HALO_RUN_NAME=sample-full1 modal run entry/modal/sample_modal.py --run-name full1 \
      --rows /path/to/rows_train.jsonl --adapter full1/out/checkpoint-N --out /path/to/samples.jsonl

Picks a balanced half answer / half refusal slice of the rows, uploads it as
<run-name>/prompts.jsonl, samples k completions per prompt, and writes
<out> as {"item_id", "completions": [k strings]} rows, the format
`python -m entry.colorado_data.grpo_rows` reads. Pass --adapter "" to sample the
base model only.

The adapter is merged into the base weights with Halo's merge_peft_adapters.py
first: loading the adapter through PEFT does not work, because its target names
do not match the raw transformers modules. Decoding samples at temperature 0.8.
"""

import json
import os
import random
import tempfile
from pathlib import Path

import modal

RUN_NAME = os.environ.get("HALO_RUN_NAME", "sample").strip() or "sample"
app = modal.App(f"halo-sample-{RUN_NAME}")

vol = modal.Volume.from_name("halo-data", create_if_missing=True)
DATA = "/data"
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
# Inkling-2-Mini's chat template does not open the assistant turn itself.
ASSISTANT_HEADER = "<|message_model|><|content_text|>"

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])  # clear the NGC entrypoint
    .env({"HF_HOME": f"{DATA}/hf", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)


@app.function(gpu="H200", image=image, timeout=4 * 3600, volumes={DATA: vol})
def sample(
    run_name: str,
    adapter: str,
    k: int = 8,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_new_tokens: int = 600,
    batch: int = 4,
) -> list[dict]:
    """Merge the adapter if one is given, then draw k answers per uploaded prompt."""
    import subprocess

    import torch
    import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_mod
    from transformers import AutoTokenizer

    source = BASE_MODEL
    if adapter:
        source = f"{DATA}/{adapter.rstrip('/')}-merged"
        if not Path(source, "config.json").exists():
            cmd = [
                "python", "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir", f"{DATA}/{adapter}", "--output_dir", source,
            ]
            print("running:", " ".join(cmd), flush=True)
            subprocess.run(cmd, cwd="/workspace", check=True)
            vol.commit()

    tok = AutoTokenizer.from_pretrained(source)
    tok.padding_side = "left"  # needed for batched generation with a decoder-only model
    # The Inkling2 loop config is not mapped by AutoModelForCausalLM; take the class directly.
    causal_lm = next(
        value for key, value in vars(loop_mod).items()
        if key.endswith("ForCausalLM") and isinstance(value, type)
    )
    model = causal_lm.from_pretrained(source, dtype=torch.bfloat16, device_map="cuda").eval()

    rows = [
        json.loads(line)
        for line in open(f"{DATA}/{run_name}/prompts.jsonl", encoding="utf-8")
        if line.strip()
    ]
    prompts = []
    for row in rows:
        # Same system + user turns the model was trained on; the assistant turn is what we sample.
        turns = [message for message in row["messages"] if message["role"] in ("system", "user")]
        prompts.append(tok.apply_chat_template(turns, tokenize=False, add_generation_prompt=True) + ASSISTANT_HEADER)

    results = []
    for start in range(0, len(prompts), batch):
        encoded = tok(prompts[start:start + batch], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=k,
                max_new_tokens=max_new_tokens,
                pad_token_id=tok.pad_token_id,
            )
        prompt_width = encoded["input_ids"].shape[1]
        for offset, row in enumerate(rows[start:start + batch]):
            completions = [
                tok.decode(generated[offset * k + draw][prompt_width:], skip_special_tokens=True).strip()
                for draw in range(k)
            ]
            results.append({"item_id": row["meta"]["item_id"], "completions": completions})
        print(f"sampled {len(results)}/{len(rows)}", flush=True)
    return results


def _pick(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Take n rows, two thirds answer and one third refusal where each kind has enough.

    Refusals are already near 100%, so most of the learning signal is in answerable rows.
    """
    rng = random.Random(seed)
    answers = [row for row in rows if (row.get("meta") or {}).get("kind") == "answer"]
    refusals = [row for row in rows if (row.get("meta") or {}).get("kind") == "refusal"]
    rng.shuffle(answers)
    rng.shuffle(refusals)
    half = (2 * n) // 3
    picked = answers[:half] + refusals[: n - half]
    if len(picked) < n:
        rest = answers[half:] + refusals[n - half :]
        rng.shuffle(rest)
        picked.extend(rest[: n - len(picked)])
    rng.shuffle(picked)
    return picked


@app.local_entrypoint()
def main(
    run_name: str,
    rows: str,
    out: str,
    adapter: str,
    n_prompts: int = 500,
    seed: int = 0,
    k: int = 8,
):
    """Upload a balanced prompt slice, sample k completions per prompt, save locally."""
    with open(rows, encoding="utf-8") as handle:
        all_rows = [json.loads(line) for line in handle if line.strip()]
    picked = _pick(all_rows, n_prompts, seed)
    print(f"picked {len(picked)}/{len(all_rows)} prompts", flush=True)

    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as handle:
        for row in picked:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        upload = handle.name
    try:
        with vol.batch_upload(force=True) as batch:
            batch.put_file(upload, f"{run_name}/prompts.jsonl")
    finally:
        os.unlink(upload)

    results = sample.remote(run_name, adapter, k=k)
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(result, ensure_ascii=False) + "\n" for result in results),
        encoding="utf-8",
    )
    print(f"wrote {len(results)} sampled prompts to {path}")
