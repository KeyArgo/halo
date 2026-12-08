"""Modal launcher: run one offline GRPO job on a single H200.

Uploads the GRPO rows (prompt / completions / rewards) into a shared volume, then
runs the repo trainer (scripts/training/grpo/offline.py) against a recipe whose
dataset / output_dir / model_name_or_path are rewritten to point at this run's
paths on the volume.

Usage:
  HALO_RUN_NAME=my-grpo modal run entry/modal/grpo_modal.py --run-name my-grpo \
      --rows /path/to/grpo.jsonl --recipe entry/recipes/inkling2-mini-grounded-grpo-offline.yaml \
      --base-model /data/my-sft-run/out/checkpoint-N-merged [--seed 0]

The app name embeds the run name (from HALO_RUN_NAME at import, so set it to match
--run-name). Two runs that share an app name cancel each other.
"""

import os
import subprocess
import sys

import modal

# The App name is fixed when the module is imported, before CLI args are parsed,
# so the run name comes from the environment. Set HALO_RUN_NAME to the same value
# you pass to --run-name.
RUN_NAME = os.environ.get("HALO_RUN_NAME", "dev").strip() or "dev"
app = modal.App(f"halo-grpo-{RUN_NAME}")

# Shared volume: GRPO rows go in, checkpoints come out.
vol = modal.Volume.from_name("halo-data", create_if_missing=True)
DATA = "/data"

# Image: White Circle's prebuilt Halo release (trainer already in /workspace), so
# nothing is compiled per run. Our recipes live under entry/, which it lacks.
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])  # clear the NGC entrypoint
    .env(
        {
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "CUDA_VISIBLE_DEVICES": "0",
        }
    )
    .add_local_dir("entry", "/workspace/entry", ignore=["**/__pycache__", "*.jsonl"])
)


@app.function(
    gpu="H200",
    image=image,
    timeout=4 * 3600,  # hard cap so a hung job cannot burn credit
    volumes={DATA: vol},
)
def train_grpo(run_name: str, recipe_rel: str, base_model: str, seed: int):
    """Repoint the recipe at this run's data, output and base model, then train."""
    import yaml

    run_dir = f"{DATA}/{run_name}"
    out_dir = f"{run_dir}/out"
    os.makedirs(out_dir, exist_ok=True)

    # Load the repo recipe and rewrite it to this run's data, output and model.
    with open(f"/workspace/{recipe_rel}") as fh:
        recipe = yaml.safe_load(fh)
    recipe["dataset"] = [f"{run_dir}/grpo.jsonl"]
    recipe["output_dir"] = out_dir
    recipe["model_name_or_path"] = base_model
    with open("/tmp/recipe.yaml", "w") as fh:
        yaml.safe_dump(recipe, fh)

    # Run the trainer, streaming its output back to the launcher as it goes.
    cmd = [
        "python", "scripts/training/grpo/offline.py", "/tmp/recipe.yaml",
        f"--seed={seed}", "--report_to=none",
    ]
    proc = subprocess.Popen(
        cmd, cwd="/workspace",
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    for line in proc.stdout:
        print(line, end="", flush=True)
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"offline.py exited with code {code}")

    vol.commit()
    return sorted(os.listdir(out_dir))


@app.local_entrypoint()
def main(run_name: str, rows: str, recipe: str, base_model: str, seed: int = 0):
    """Upload the local GRPO rows into the volume, then launch one training run."""
    if run_name != RUN_NAME:
        print(
            f"warning: app name uses HALO_RUN_NAME={RUN_NAME!r} but "
            f"--run-name={run_name!r}; export HALO_RUN_NAME={run_name} to match.",
            file=sys.stderr,
        )

    # Upload local rows -> /data/<run_name>/grpo.jsonl inside the volume.
    with vol.batch_upload(force=True) as batch:
        batch.put_file(rows, f"{run_name}/grpo.jsonl")

    files = train_grpo.remote(run_name, recipe, base_model, seed)
    print("output files:", files)
