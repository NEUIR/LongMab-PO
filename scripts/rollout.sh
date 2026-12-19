#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python}"
export MODEL_PATH="${MODEL_PATH:-meta-llama/Llama-3.1-8B-Instruct}"
export CHUNK_SIZE="${CHUNK_SIZE:-1500}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export ROUNDS="${ROUNDS:-30}"
export TOP_K="${TOP_K:-4}"
export INIT_METHOD="${INIT_METHOD:-probe_similarity}"
export ALPHA="${ALPHA:-1.0}"
export SAMPLING_STRATEGY="${SAMPLING_STRATEGY:-ucb}"
export SEED="${SEED:-42}"
export START="${START:-0}"
export END="${END:-5000}"
export TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
export INPUT_FILE="${INPUT_FILE:-$REPO_ROOT/data/train_data/${CHUNK_SIZE}/step1_passage2probe_${START}_${END}.jsonl}"
export OUTPUT_FILE="${OUTPUT_FILE:-$REPO_ROOT/data/train_data/${CHUNK_SIZE}/step2_rollout_top${TOP_K}_rounds${ROUNDS}_${START}_${END}.jsonl}"

echo "Model Path: $MODEL_PATH"
echo "Running rollout ($SAMPLING_STRATEGY, alpha=$ALPHA, init=$INIT_METHOD) from $START to $END"

"$PYTHON_BIN" "$REPO_ROOT/src/syn_po_data/rollout.py" \
  --model_path "$MODEL_PATH" \
  --input_dir "$INPUT_FILE" \
  --output_dir "$OUTPUT_FILE" \
  --rounds "$ROUNDS" \
  --top_k "$TOP_K" \
  --init_method "$INIT_METHOD" \
  --alpha "$ALPHA" \
  --sampling_strategy "$SAMPLING_STRATEGY" \
  --seed "$SEED" \
  --tensor_parallel_size "$TENSOR_PARALLEL_SIZE" \
  "$@"
