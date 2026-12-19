#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
# Optional for debugging CUDA kernel errors (throttles multi-GPU throughput if enabled):
# export CUDA_LAUNCH_BLOCKING=1

export FORCE_TORCHRUN="${FORCE_TORCHRUN:-1}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
export NNODES="${NNODES:-1}"
export NODE_RANK="${NODE_RANK:-${RANK:-0}}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-2348}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

YAML_FILE="${YAML_FILE:-$SCRIPT_DIR/llama3_qlora_dpo.yaml}"
LLAMAFACTORY_TRAIN_CMD="${LLAMAFACTORY_TRAIN_CMD:-llamafactory-cli train}"

echo "REPO_ROOT=$REPO_ROOT"
echo "YAML_FILE=$YAML_FILE"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "NPROC_PER_NODE=$NPROC_PER_NODE NNODES=$NNODES NODE_RANK=$NODE_RANK"
echo "MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT"

cd "$SCRIPT_DIR"
read -r -a TRAIN_CMD <<< "$LLAMAFACTORY_TRAIN_CMD"
"${TRAIN_CMD[@]}" "$YAML_FILE" "$@"
