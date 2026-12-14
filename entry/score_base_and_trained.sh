#!/usr/bin/env bash
# One command that scores the base model and the published adapter on a public eval set.
#
#   bash entry/score_base_and_trained.sh [eval file] [--modal]
#     default eval file: rows_test.jsonl (Colorado 306)
#
# Eval files in Inovin/colorado-quote-cite-eval: rows_test.jsonl, ood_eval_60.jsonl,
# ny_court_opinions_160.jsonl.
#
# Default mode runs locally on 1x GPU inside the public Halo image with NO tokens required
# (anonymous public Hugging Face downloads + scripts/after_training/merge_peft_adapters.py).
# Pass --modal to run the GPU generation via Modal instead (requires `modal` logged in).
set -euo pipefail

EVAL_FILE="rows_test.jsonl"
USE_MODAL=0
for arg in "$@"; do
  if [ "$arg" = "--modal" ]; then
    USE_MODAL=1
  else
    EVAL_FILE="$arg"
  fi
done

ADAPTER_REPO="Inovin/inkling2-mini-co-grounded-sft"
EVAL_REPO="Inovin/colorado-quote-cite-eval"
ADAPTER_TAG="cf-v1-public"
RUN_NAME="score-${EVAL_FILE%.jsonl}"
WORK="./eval_out/${RUN_NAME}"

python3 - "$EVAL_REPO" "$EVAL_FILE" "$ADAPTER_REPO" <<'PY'
import sys
from huggingface_hub import hf_hub_download, snapshot_download
eval_repo, eval_file, adapter_repo = sys.argv[1:4]
hf_hub_download(repo_id=eval_repo, filename=eval_file, repo_type="dataset", local_dir="./data")
snapshot_download(repo_id=adapter_repo, local_dir="./adapter")
PY

if [ "$USE_MODAL" -eq 1 ]; then
  modal volume put --force halo-data ./adapter "$ADAPTER_TAG"
  HALO_RUN_NAME="$RUN_NAME" modal run entry/modal/eval_modal.py \
    --run-name "$RUN_NAME" --rows "./data/$EVAL_FILE" --adapter "$ADAPTER_TAG" --out-dir "$WORK"
else
  rm -rf "./adapter-merged"
  python3 entry/colorado_data/eval_local.py \
    --rows "./data/$EVAL_FILE" \
    --adapter-dir "./adapter" \
    --merged-dir "./adapter-merged" \
    --out-dir "$WORK" \
    --tag "$ADAPTER_TAG"
fi

for tag in base "$ADAPTER_TAG"; do
  echo "== $tag on $EVAL_FILE"
  python3 entry/colorado_data/check.py --style grounded --rows "./data/$EVAL_FILE" --outputs "$WORK/$tag.jsonl"
done
