# GDesigner

## Overview

We provide the code of our paper. The algorithm implementation code is in `GDesigner` folder, and the experimental code is in `experiments` folder.

## Quick Start

### Install packages

```bash
conda create -n gdesigner python=3.10
conda activate gdesigner
pip install -r requirements.txt
```

### Add API keys in `template.env` and change its name to `.env`

```python
BASE_URL = "" # the BASE_URL of OpenAI LLM backend
API_KEY = "" # for OpenAI LLM backend
```

### Download Datasets

Download MMLU, HumanEval and GSM8K datasets from MMLU, HumanEval and GSM8K. And put them in different folders.

### Run GDesigner on MMLU by running the following scripts

```bash
python experiments/run_mmlu.py --mode FullConnected --batch_size 4 --agent_nums 6 --num_iterations 10 --num_rounds 1 --optimized_spatial
```

The above code verifies the experimental results of the `mmlu` dataset under different topologies.

We also provide experimental code for other datasets and topologies.You can refer to `experiments/run_humaneval.py` and `experiments/run_gsm8k.py`.

For example, if you want to verify the results on the `gsm8k` dataset, you can execute the following command

```bash
python experiments/run_gsm8k.py --mode FullConnected --batch_size 4 --agent_nums 4 --num_iterations 10 --num_rounds 1 --optimized_spatial
```

## Reproducibility FAQ

To further support the reproducibility of this project, we revisited and moderately refactored the codebase, re-ran most of the experiments, and organized one-click scripts for training and evaluation. Notably, for faster experimentation, we replaced the model backbone with `Qwen3.5-4B` (no-thinking). Therefore, the results below should not be viewed as a direct reproduction of the original paper's exact numbers, but rather as a helpful and verifiable reference.

**Q: How to prepare the 6 benchmark datasets?**

Datasets are not bundled in this repository. Run our one-click preparation script, which downloads [cais/mmlu](https://huggingface.co/datasets/cais/mmlu), [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k), [ChilleD/MultiArith](https://huggingface.co/datasets/ChilleD/MultiArith), [ChilleD/SVAMP](https://huggingface.co/datasets/ChilleD/SVAMP), [deepmind/aqua_rat](https://huggingface.co/datasets/deepmind/aqua_rat), and [openai/openai_humaneval](https://huggingface.co/datasets/openai/openai_humaneval) into `datasets/`:

```bash
python3 scripts/prepare_datasets.py --output_dir datasets
```

**Q: How to run the main experiments (Table 1 / 2, 6 benchmarks)?**

We provide a one-click script:

```bash
BASE_URL="http://127.0.0.1:8001/v1" MODEL_NAME="Qwen/Qwen3.5-4B" bash scripts/repro_main.sh
```

Results (`Qwen3.5-4B`, no-thinking):

| Benchmark | G-Designer (Ours) | Complete (r=3) | Complete-ST | GPTSwarm | CoT |
|---|---:|---:|---:|---:|---:|
| MMLU | **85.62%** | 84.97% | 83.01% | 81.70% | 78.43% |
| GSM8K | **94.84%** | 92.72% | 93.10% | 92.19% | 93.71% |
| MultiArith | **98.85%** | 97.88% | 97.50% | 97.69% | 98.27% |
| SVAMP | **94.00%** | 93.00% | 92.67% | 91.33% | 93.67% |
| AQuA | **92.13%** | 90.55% | 90.55% | 89.76% | 90.55% |
| HumanEval | **87.10%** | 84.68% | 83.06% | 81.45% | 82.26% |
| **Avg** | **92.09%** | 90.63% | 89.98% | 89.02% | 89.48% |

> **Note on communication rounds:** `G-Designer` and `Complete (r=3)` are evaluated with `num_rounds = 3` (with `G-Designer` using diagonal `--self_temporal` continuity across rounds and `Complete (r=3)` using spatial edges only). For reference, the shared baseline columns (`Complete-ST`, `GPTSwarm`, and `CoT`) follow the unified 2-round setting on MMLU/math benchmarks and 4-round setting on HumanEval, so round configurations are not strictly identical across all columns.

**Q: How to run the scalability experiment (Table 8, MMLU `N = 5, 10, 20`)?**

```bash
BASE_URL="http://127.0.0.1:8001/v1" MODEL_NAME="Qwen/Qwen3.5-4B" bash scripts/repro_scalability.sh
```

Results (MMLU):

| Scale | G-Designer (Ours) | Chain | Complete | GPTSwarm |
|---|---:|---:|---:|---:|
| N = 5 | 81.70% | 83.66% | 81.05% | 77.78% |
| N = 10 | **85.62%** | 83.01% | 83.01% | 81.05% |
| N = 20 | **87.58%** | 85.62% | 85.62% | 83.66% |

## Acknowledgement

This code refers to [GPTSwarm](https://github.com/metauto-ai/GPTSwarm).
