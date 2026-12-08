"""Modal launcher: run one Inkling-2-Small LoRA SFT job on two B300s.

Uploads the training rows into a shared volume, then runs the repo trainer
(scripts/training/sft.py) under torchrun with EP2 against a recipe whose
dataset / output_dir / max_steps are rewritten to point at this run's paths on
the volume. The release has no bf16 checkpoint, so its experts stay frozen in
their shipped NVFP4/MXFP8 precision (frozen_quantized_experts) and only the text
tower's attention trains.

Usage:
  HALO_RUN_NAME=my-run modal run entry/modal/train_small_modal.py --run-name my-run \
      --rows /path/to/rows.jsonl --recipe entry/recipes/inkling2-small-grounded.yaml [--seed 0] [--smoke]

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
app = modal.App(f"halo-sft-small-{RUN_NAME}")

# Shared volume: training rows go in, checkpoints come out.
vol = modal.Volume.from_name("halo-data", create_if_missing=True)
DATA = "/data"

# Image: White Circle's prebuilt Halo release for Blackwell (trainer already in
# /workspace), so nothing is compiled per run. Our recipes live under entry/,
# which it lacks. blackwell-1.3.0 is the immutable pin beside hopper-1.3.0.
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])  # clear the NGC entrypoint
    .env(
        {
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "CUDA_VISIBLE_DEVICES": "0,1",
        }
    )
    .add_local_dir("entry", "/workspace/entry", ignore=["**/__pycache__", "*.jsonl"])
)


@app.function(
    gpu="B300:2",
    image=image,
    timeout=6 * 3600,  # hard cap so a hung job cannot burn credit
    volumes={DATA: vol},
)
def train(run_name: str, recipe_rel: str, seed: int, max_steps: int):
    """Repoint the recipe at this run's paths and run the trainer on the GPUs."""
    import yaml

    run_dir = f"{DATA}/{run_name}"
    out_dir = f"{run_dir}/out"
    os.makedirs(out_dir, exist_ok=True)

    # Load the repo recipe and rewrite it to this run's data and output.
    with open(f"/workspace/{recipe_rel}") as fh:
        recipe = yaml.safe_load(fh)
    recipe["dataset"] = [f"{run_dir}/train.jsonl"]
    recipe["output_dir"] = out_dir
    if max_steps > 0:
        recipe["max_steps"] = max_steps
    with open("/tmp/recipe.yaml", "w") as fh:
        yaml.safe_dump(recipe, fh)

    # Two ranks, one node: EP2 over the frozen expert banks. Stream the output back.
    cmd = [
        "torchrun", "--standalone", "--nproc_per_node=2",
        "scripts/training/sft.py", "/tmp/recipe.yaml",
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
        raise RuntimeError(f"sft.py exited with code {code}")

    vol.commit()
    return sorted(os.listdir(out_dir))


@app.local_entrypoint()
def main(
    run_name: str,
    rows: str,
    recipe: str,
    seed: int = 0,
    max_steps: int = 0,
    smoke: bool = False,
):
    """Upload the local rows into the volume, then launch one training run."""
    if run_name != RUN_NAME:
        print(
            f"warning: app name uses HALO_RUN_NAME={RUN_NAME!r} but "
            f"--run-name={run_name!r}; export HALO_RUN_NAME={run_name} to match.",
            file=sys.stderr,
        )
    if smoke:
        max_steps = 5

    # Upload local rows -> /data/<run_name>/train.jsonl inside the volume.
    with vol.batch_upload(force=True) as batch:
        batch.put_file(rows, f"{run_name}/train.jsonl")

    files = train.remote(run_name, recipe, seed, max_steps)
    print("output files:", files)
