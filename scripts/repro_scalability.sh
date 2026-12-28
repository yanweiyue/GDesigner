#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8001/v1}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3.5-4B}"
DATA_DIR="${DATA_DIR:-datasets}"
OUT_DIR="${OUT_DIR:-results/scalability}"

for N in 5 10 20; do
  for METHOD in Chain Complete GPTSwarm; do
    python3 experiments/run_experiment.py \
      --benchmark mmlu --method "${METHOD}" \
      --dataset_dir "${DATA_DIR}" --llm_name "${MODEL_NAME}" --base_url "${BASE_URL}" \
      --num_agents "${N}" --num_rounds 3 --max_tokens 8192 --temperature 0.6 \
      --output_dir "${OUT_DIR}/N${N}_${METHOD}"
  done
  python3 experiments/run_experiment.py \
    --benchmark mmlu --method GDesigner \
    --dataset_dir "${DATA_DIR}" --llm_name "${MODEL_NAME}" --base_url "${BASE_URL}" \
    --num_agents "${N}" --num_rounds 3 --batch_size 8 --num_iterations 6 --num_samples 4 \
    --tau 0.5 --zeta 0.1 --self_temporal --max_tokens 8192 --temperature 0.6 \
    --output_dir "${OUT_DIR}/N${N}_GDesigner"
done
