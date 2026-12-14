#!/usr/bin/env python3
"""Local single-GPU eval: generate greedy answers for base and merged adapter
on the Halo container image without Modal or tokens.

Writes <out-dir>/base.jsonl and <out-dir>/<tag>.jsonl as {"item_id", "output"} rows
for entry/colorado_data/check.py.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
BASE_REVISION = "fcd43a42"
ASSISTANT_HEADER = "<|message_model|><|content_text|>"


def generate(source: str, rows_path: Path, out_path: Path, max_new_tokens: int, batch: int, revision: str | None = None):
    import torch
    import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_mod
    from transformers import AutoTokenizer

    kw = {"revision": revision} if revision else {}
    tok = AutoTokenizer.from_pretrained(source, **kw)
    tok.padding_side = "left"
    causal_lm = next(
        v for k, v in vars(loop_mod).items()
        if k.endswith("ForCausalLM") and isinstance(v, type)
    )
    model = causal_lm.from_pretrained(source, dtype=torch.bfloat16, device_map="cuda", **kw).eval()

    rows = [json.loads(line) for line in rows_path.open(encoding="utf-8") if line.strip()]
    prompts = [
        tok.apply_chat_template(
            [m for m in row["messages"] if m["role"] in ("system", "user")],
            tokenize=False,
            add_generation_prompt=True,
        ) + ASSISTANT_HEADER
        for row in rows
    ]

    results = []
    for start in range(0, len(prompts), batch):
        encoded = tok(prompts[start:start + batch], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tok.pad_token_id,
            )
        for offset, row in enumerate(rows[start:start + batch]):
            text = tok.decode(generated[offset][encoded["input_ids"].shape[1]:], skip_special_tokens=True)
            results.append({"item_id": row["meta"]["item_id"], "output": text.strip()})
        print(f"[{out_path.stem}] answered {len(results)}/{len(rows)}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8")
    del model
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", required=True, type=Path)
    p.add_argument("--adapter-dir", required=True, type=Path)
    p.add_argument("--merged-dir", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--tag", default="cf-v1-public")
    p.add_argument("--max-new-tokens", type=int, default=600)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--skip-base", action="store_true")
    args = p.parse_args()

    if not (args.merged_dir / "config.json").exists():
        cmd = [
            sys.executable, "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir", str(args.adapter_dir),
            "--output_dir", str(args.merged_dir),
        ]
        print("running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

    if not args.skip_base:
        generate(BASE_MODEL, args.rows, args.out_dir / "base.jsonl", args.max_new_tokens, args.batch, revision=BASE_REVISION)
    generate(str(args.merged_dir), args.rows, args.out_dir / f"{args.tag}.jsonl", args.max_new_tokens, args.batch)


if __name__ == "__main__":
    main()
