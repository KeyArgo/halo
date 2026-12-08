"""Modal eval: generate answers for the held-out rows with the base model and/or a
trained adapter, then score them locally with entry/colorado_data/check.py.

Usage (from the repo root):
  HALO_RUN_NAME=eval-full1 modal run entry/modal/eval_modal.py --run-name full1 \
      --rows /path/to/rows_test.jsonl --adapter full1/out/checkpoint-N --out-dir /path/to/outputs

Writes <out-dir>/base.jsonl and <out-dir>/<adapter tag>.jsonl as {"item_id", "output"} rows, the
format `check.py --rows ... --outputs ...` reads. Pass --adapter "" to run the base model only.

The adapter is merged into the base weights with Halo's merge_peft_adapters.py first: loading
the adapter through PEFT does not work, because its target names do not match the raw
transformers modules. Decoding is greedy, so the same rows give the same answers.
"""

import json
import os
from pathlib import Path

import modal

RUN_NAME = os.environ.get("HALO_RUN_NAME", "eval").strip() or "eval"
app = modal.App(f"halo-eval-{RUN_NAME}")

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


@app.function(gpu="H200", image=image, timeout=2 * 3600, volumes={DATA: vol})
def generate(run_name: str, adapter: str, max_new_tokens: int = 600, batch: int = 6) -> list[dict]:
    """Merge the adapter if one is given, then answer every held-out row greedily."""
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

    rows = [json.loads(line) for line in open(f"{DATA}/{run_name}/test.jsonl", encoding="utf-8") if line.strip()]
    prompts = []
    for row in rows:
        # Same system + user turns the model was trained on; the assistant turn is what we score.
        turns = [message for message in row["messages"] if message["role"] in ("system", "user")]
        prompts.append(tok.apply_chat_template(turns, tokenize=False, add_generation_prompt=True) + ASSISTANT_HEADER)

    results = []
    for start in range(0, len(prompts), batch):
        encoded = tok(prompts[start:start + batch], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            generated = model.generate(
                **encoded, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id
            )
        for offset, row in enumerate(rows[start:start + batch]):
            text = tok.decode(generated[offset][encoded["input_ids"].shape[1]:], skip_special_tokens=True)
            results.append({"item_id": row["meta"]["item_id"], "output": text.strip()})
        print(f"answered {len(results)}/{len(rows)}", flush=True)
    return results


@app.local_entrypoint()
def main(run_name: str, rows: str, out_dir: str, adapter: str = "", skip_base: bool = False):
    """Upload the held-out rows, generate with base and/or the adapter, save outputs locally."""
    with vol.batch_upload(force=True) as batch:
        batch.put_file(rows, f"{run_name}/test.jsonl")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    targets = ([] if skip_base else [("base", "")]) + ([(adapter.replace("/", "_"), adapter)] if adapter else [])
    for tag, source in targets:
        results = generate.remote(run_name, source)
        path = out / f"{tag}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8")
        print(f"wrote {len(results)} outputs to {path}")
