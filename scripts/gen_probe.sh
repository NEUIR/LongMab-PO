#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python}"
export MODEL_PATH="${MODEL_PATH:-meta-llama/Llama-3.1-8B-Instruct}"
export EMBEDDING_MODEL_PATH="${EMBEDDING_MODEL_PATH:-openbmb/MiniCPM-Embedding}"
export RAW_DATASET="${RAW_DATASET:-${RAW_DARASET:-$REPO_ROOT/data/train_data/raw_data_42_8k_16k.jsonl}}"
export CHUNK_SIZE="${CHUNK_SIZE:-1500}"
export START="${START:-0}"
export END="${END:-5000}"
export OUTPUT_FILE="${OUTPUT_FILE:-$REPO_ROOT/data/train_data/${CHUNK_SIZE}/step1_passage2probe_${START}_${END}.jsonl}"
export TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

echo "Model Path: $MODEL_PATH"
echo "Embedding Model Path: $EMBEDDING_MODEL_PATH"
echo "Running gen_probe from $START to $END"

"$PYTHON_BIN" "$REPO_ROOT/src/syn_po_data/gen_probe.py" \
  --model_path "$MODEL_PATH" \
  --embedding_model_path "$EMBEDDING_MODEL_PATH" \
  --input_dir "$RAW_DATASET" \
  --output_dir "$OUTPUT_FILE" \
  --chunk_size "$CHUNK_SIZE" \
  --start "$START" \
  --end "$END" \
  --tensor_parallel_size "$TENSOR_PARALLEL_SIZE" \
  "$@"
