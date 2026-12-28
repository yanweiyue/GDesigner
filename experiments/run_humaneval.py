import argparse
import asyncio
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import List

import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.stdout.reconfigure(encoding="utf-8")

import GDesigner.agents
import GDesigner.llm
import GDesigner.prompt
from GDesigner.graph.graph import Graph, compute_reinforce_advantages
from GDesigner.llm.gpt_chat import close_llm_pool, configure_llm_pool
from GDesigner.tools.coding.python_executor import PyExecutor, extract_python_code
from GDesigner.tools.reader.readers import JSONLReader
from GDesigner.utils.const import GDesigner_ROOT
from GDesigner.utils.globals import Time
from experiments.topologies import build_node_kwargs, build_topology_masks

def get_kwargs(mode: str, N: int):
    spatial_masks, temporal_masks = build_topology_masks(mode, N)
    node_kwargs = build_node_kwargs(
        domain="humaneval",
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
    parser = argparse.ArgumentParser(description="GDesigner Experiments on HumanEval")
    parser.add_argument("--dataset_json", type=str, default="datasets/humaneval/humaneval-py.jsonl")
    parser.add_argument("--llm_name", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--base_url", type=str, default=None)
    parser.add_argument("--max_concurrency", type=int, default=512)
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument(
        "--mode",
        type=str,
        default="FullConnected",
        choices=["DirectAnswer", "FullConnected", "Random", "Chain", "Debate", "Layered", "Star", "Tree"],
    )
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_rounds", type=int, default=3)
    parser.add_argument("--num_iterations", type=int, default=10)
    parser.add_argument("--domain", type=str, default="humaneval")
    parser.add_argument("--agent_names", nargs="+", type=str, default=["CodeWriting"])
    parser.add_argument("--agent_nums", nargs="+", type=int, default=[5])
    parser.add_argument("--decision_method", type=str, default="FinalWriteCode")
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
        dataset = JSONLReader.parse_file(args.dataset_json)
        current_time = Time.instance().value or time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
        result_dir = Path(f"{GDesigner_ROOT}/result/eval")
        result_dir.mkdir(parents=True, exist_ok=True)
        result_file = result_dir / f"{args.llm_name.replace('/', '_')}_{current_time}.json"

        agent_names = [name for name, num in zip(args.agent_names, args.agent_nums) for _ in range(num)]
        if args.mode == "DirectAnswer":
            agent_names = agent_names[:1]
        kwargs = get_kwargs(args.mode, len(agent_names))
        graph = Graph(
            domain="humaneval",
            llm_name=args.llm_name,
            agent_names=agent_names,
            decision_method="FinalDirect" if args.mode == "DirectAnswer" else args.decision_method,
            optimized_spatial=args.optimized_spatial,
            optimized_temporal=args.optimized_temporal,
            **kwargs,
        )
        params = graph.trainable_parameters()
        optimizer = torch.optim.Adam(params, lr=args.lr) if params else None
        ema_baseline = 0.5
        executor = PyExecutor()

        num_batches = math.ceil(len(dataset) / args.batch_size)
        total_solved, total_executed = 0, 0
        all_results = []

        for i_batch in range(num_batches):
            current_batch = dataset[i_batch * args.batch_size : (i_batch + 1) * args.batch_size]
            if not current_batch:
                break
            clones = [graph.clone_for_execution() for _ in current_batch]
            tasks = [
                asyncio.create_task(clone.arun({"task": rec["prompt"]}, args.num_rounds))
                for clone, rec in zip(clones, current_batch)
            ]
            raw_results = await asyncio.gather(*tasks)
            raw_answers, log_probs = zip(*raw_results)

            utilities: List[float] = []
            for rec, answer in zip(current_batch, raw_answers):
                code = extract_python_code(answer[0])
                is_solved = await executor.aevaluate(
                    name=rec.get("entry_point"),
                    func=code,
                    test=rec["test"],
                    timeout=15.0,
                    prompt=rec.get("prompt"),
                )
                total_solved += int(is_solved)
                total_executed += 1
                utilities.append(1.0 if is_solved else 0.0)
                all_results.append(
                    {
                        "Question": rec["prompt"],
                        "Attempt answer": code,
                        "Solved": is_solved,
                        "Accuracy": total_solved / total_executed,
                    }
                )

            if optimizer is not None and (graph.optimized_spatial or graph.optimized_temporal):
                advantages, ema_baseline = compute_reinforce_advantages(utilities, 1, ema_baseline)
                utility_loss = torch.mean(torch.stack([-lp * adv for lp, adv in zip(log_probs, advantages)]))
                kl_loss = torch.mean(torch.stack([c.last_aux_losses["kl_loss"] for c in clones]))
                anchor_loss = torch.mean(torch.stack([c.last_aux_losses["anchor_loss"] for c in clones]))
                sparse_loss = torch.mean(torch.stack([c.last_aux_losses["sparse_loss"] for c in clones]))
                total_loss = utility_loss + kl_loss + anchor_loss + sparse_loss
                optimizer.zero_grad()
                if total_loss.requires_grad:
                    total_loss.backward()
                    optimizer.step()

            if i_batch + 1 == args.num_iterations and (graph.optimized_spatial or graph.optimized_temporal):
                graph.eval_mode()
                total_solved, total_executed = 0, 0

        with open(result_file, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
    finally:
        await close_llm_pool()

if __name__ == "__main__":
    asyncio.run(main())
