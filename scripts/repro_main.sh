#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8001/v1}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3.5-4B}"
DATA_DIR="${DATA_DIR:-datasets}"
OUT_DIR="${OUT_DIR:-results/main}"

for BENCH in mmlu gsm8k multiarith svamp aqua humaneval; do
  python3 experiments/run_experiment.py \
    --benchmark "${BENCH}" --method Complete \
    --dataset_dir "${DATA_DIR}" --llm_name "${MODEL_NAME}" --base_url "${BASE_URL}" \
    --num_agents 5 --num_rounds 3 --max_tokens 8192 --temperature 0.6 \
    --output_dir "${OUT_DIR}/${BENCH}_Complete"

  ZETA=0.1
  THRESH=0.5
  if [[ "${BENCH}" == "gsm8k" ]]; then
    ZETA=0.15
    THRESH=0.56
  fi
  python3 experiments/run_experiment.py \
    --benchmark "${BENCH}" --method GDesigner \
    --dataset_dir "${DATA_DIR}" --llm_name "${MODEL_NAME}" --base_url "${BASE_URL}" \
    --num_agents 5 --num_rounds 3 --batch_size 8 --num_iterations 6 --num_samples 4 \
    --tau 0.5 --zeta "${ZETA}" --eval_threshold "${THRESH}" --self_temporal \
    --max_tokens 8192 --temperature 0.6 \
    --output_dir "${OUT_DIR}/${BENCH}_GDesigner"
done
