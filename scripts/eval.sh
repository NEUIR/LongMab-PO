#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export INPUT_DIR="${INPUT_DIR:-$REPO_ROOT/data/test_data}"
export TEMPERATURE="${TEMPERATURE:-0.0}"
export BATCH_SIZE="${BATCH_SIZE:-10}"
export MAX_INPUT_LEN="${MAX_INPUT_LEN:-100000}"
export MAX_OUTPUT_LEN="${MAX_OUTPUT_LEN:-1024}"
export TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
export MODEL_PATH="${MODEL_PATH:-meta-llama/Llama-3.1-8B-Instruct}"
export OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/result}"

echo "Running evaluation for model: $MODEL_PATH"
echo "Output will be saved to: $OUTPUT_DIR"

"$PYTHON_BIN" "$REPO_ROOT/src/evaluation/eval.py" \
  --model_path "$MODEL_PATH" \
  --input_dir "$INPUT_DIR" \
  --output_dir "$OUTPUT_DIR" \
  --temperature "$TEMPERATURE" \
  --batch_size "$BATCH_SIZE" \
  --max_input_len "$MAX_INPUT_LEN" \
  --max_output_len "$MAX_OUTPUT_LEN" \
  --tensor_parallel_size "$TENSOR_PARALLEL_SIZE" \
  "$@"
