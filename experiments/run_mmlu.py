import argparse
import asyncio
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.stdout.reconfigure(encoding="utf-8")

import GDesigner.agents
import GDesigner.llm
import GDesigner.prompt
from GDesigner.graph.graph import Graph
from GDesigner.llm.gpt_chat import close_llm_pool, configure_llm_pool
from GDesigner.datasets.mmlu_dataset import MMLUDataset
from experiments.evaluate_mmlu import evaluate
from experiments.topologies import build_node_kwargs, build_topology_masks
from experiments.train_mmlu import train

def get_kwargs(mode: str, N: int):
    spatial_masks, temporal_masks = build_topology_masks(mode, N)
    node_kwargs = build_node_kwargs(
        domain="mmlu",
        n=N,
        mode=mode,
    )
    return {
        "initial_spatial_probability": 0.5,
        "fixed_spatial_masks": spatial_masks,
        "initial_temporal_probability": 0.5,
        "fixed_temporal_masks": temporal_masks,
        "node_kwargs": node_kwargs,
    }

def parse_args():
    parser = argparse.ArgumentParser(description="GDesigner MMLU Runner")
    parser.add_argument(
        "--mode",
        type=str,
        default="FullConnected",
        choices=[
            "DirectAnswer",
            "FullConnected",
            "Random",
            "Chain",
            "Debate",
            "Layered",
            "Star",
            "Tree",
            "Mesh",
        ],
    )
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument("--agent_names", nargs="+", type=str, default=["AnalyzeAgent"])
    parser.add_argument("--agent_nums", nargs="+", type=int, default=[5])
    parser.add_argument("--num_iterations", type=int, default=10)
    parser.add_argument("--num_rounds", type=int, default=3)
    parser.add_argument("--num_samples", type=int, default=4)
    parser.add_argument("--llm_name", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--base_url", type=str, default=None)
    parser.add_argument("--max_concurrency", type=int, default=512)
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--domain", type=str, default="mmlu")
    parser.add_argument("--decision_method", type=str, default="FinalRefer")
    parser.add_argument("--optimized_spatial", action="store_true")
    parser.add_argument("--optimized_temporal", action="store_true")
    args = parser.parse_args()
    if len(args.agent_names) != len(args.agent_nums):
        parser.error("The number of agent names must match the number of agent counts.")
    return args

async def main():
    args = parse_args()
    configure_llm_pool(
        base_url=args.base_url,
        max_concurrency=args.max_concurrency,
        max_tokens=args.max_tokens,
    )
    try:
        agent_names = [name for name, num in zip(args.agent_names, args.agent_nums) for _ in range(num)]
        if args.mode == "DirectAnswer":
            agent_names = agent_names[:1]
        kwargs = get_kwargs(args.mode, len(agent_names))
        graph = Graph(
            domain=args.domain,
            llm_name=args.llm_name,
            agent_names=agent_names,
            decision_method="FinalDirect" if args.mode == "DirectAnswer" else args.decision_method,
            optimized_spatial=args.optimized_spatial,
            optimized_temporal=args.optimized_temporal,
            **kwargs,
        )
        dataset_train = MMLUDataset("dev")
        dataset_val = MMLUDataset("val")

        if args.optimized_spatial or args.optimized_temporal:
            await train(
                graph=graph,
                dataset=dataset_train,
                num_iters=args.num_iterations,
                num_rounds=args.num_rounds,
                lr=args.lr,
                batch_size=args.batch_size,
                num_samples=args.num_samples,
            )

        score = await evaluate(
            graph=graph,
            dataset=dataset_val,
            num_rounds=args.num_rounds,
            limit_questions=153,
            eval_batch_size=args.eval_batch_size,
        )
        print(f"Score: {score}")
    finally:
        await close_llm_pool()

if __name__ == "__main__":
    asyncio.run(main())
