#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python}"
export MODEL_PATH="${MODEL_PATH:-meta-llama/Llama-3.1-8B-Instruct}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CHUNK_SIZE="${CHUNK_SIZE:-1500}"
export TOP_K="${TOP_K:-4}"
export ROUNDS="${ROUNDS:-30}"
export START="${START:-0}"
export END="${END:-5000}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-8192}"
export INPUT_FILE="${INPUT_FILE:-$REPO_ROOT/data/train_data/${CHUNK_SIZE}/step2_rollout_top${TOP_K}_rounds${ROUNDS}_${START}_${END}.jsonl}"
export OUTPUT_FILE="${OUTPUT_FILE:-$REPO_ROOT/data/train_data/${CHUNK_SIZE}/step3_dpodata_prompt${MAX_PROMPT_LENGTH}.jsonl}"

"$PYTHON_BIN" "$REPO_ROOT/src/syn_po_data/construct_po_data.py" \
  --model_path "$MODEL_PATH" \
  --input_dir "$INPUT_FILE" \
  --output_dir "$OUTPUT_FILE" \
  --max_prompt_length "$MAX_PROMPT_LENGTH" \
  "$@"
