#!/usr/bin/env python

import argparse
import asyncio
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import GDesigner.agents
import GDesigner.llm
import GDesigner.prompt
from GDesigner.graph.graph import Graph, compute_reinforce_advantages
from GDesigner.llm.gpt_chat import close_llm_pool, configure_llm_pool
from GDesigner.utils.globals import TokenTracker, reset_global_counters, track_tokens
from GDesigner.datasets.unified_loader import (
    DEFAULT_DATASET_DIR,
    SUPPORTED_BENCHMARKS,
    grade_prediction,
    load_benchmark_splits,
)
from experiments.topologies import (
    build_node_kwargs,
    build_topology_masks,
    get_default_agent_and_decision,
    get_default_num_rounds,
)

ALL_METHODS = [
    "DirectAnswer",
    "CoT",
    "Complete",
    "Random",
    "Chain",
    "Star",
    "Tree",
    "Layered",
    "Debate",
    "GPTSwarm",
    "GDesigner",
]

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

async def _run_single_rollout(
    master_graph: Graph,
    record: Dict[str, Any],
    benchmark: str,
    num_rounds: int,
    aggregate_mode: str,
    code_timeout: float,
) -> Dict[str, Any]:
    tracker = TokenTracker()
    realized_graph = master_graph.clone_for_execution()
    with track_tokens(tracker):
        raw_answers, log_prob = await realized_graph.arun(
            {"task": record["task"]},
            num_rounds=num_rounds,
            aggregate_mode=aggregate_mode,
        )
    raw_text = str(raw_answers[0]) if raw_answers else ""
    is_correct, parsed, parse_failed = await grade_prediction(
        benchmark=benchmark,
        raw_output=raw_text,
        record=record,
        code_timeout=code_timeout,
    )
    return {
        "record": record,
        "raw_answer": raw_text,
        "parsed_answer": parsed,
        "parse_failed": parse_failed,
        "is_correct": bool(is_correct),
        "log_prob": log_prob,
        "aux_losses": dict(realized_graph.last_aux_losses),
        "num_spatial_edges": realized_graph.num_edges,
        "inter_agent_spatial_edges": realized_graph.inter_agent_spatial_edges,
        "topology_signature": realized_graph.spatial_topology_signature,
        "num_temporal_edges": realized_graph.num_temporal_edges,
        "tokens": tracker,
    }

async def train_gdesigner(
    graph: Graph,
    train_records: List[Dict[str, Any]],
    benchmark: str,
    num_iterations: int,
    batch_size: int,
    num_samples: int,
    num_rounds: int,
    lr: float,
    aggregate_mode: str,
    code_timeout: float,
    seed: int = 42,
) -> Dict[str, Any]:
    params = graph.trainable_parameters()
    if not params or num_iterations <= 0 or not train_records:
        return {
            "train_prompt_tokens": 0,
            "train_completion_tokens": 0,
            "train_total_tokens": 0,
            "train_truncated_count": 0,
            "train_wall_time_sec": 0.0,
            "train_steps": 0,
        }

    optimizer = torch.optim.Adam(params, lr=lr)
    rng = random.Random(seed)
    order = list(range(len(train_records)))
    rng.shuffle(order)
    cursor = 0
    ema_baseline = 0.5
    best_train_obj = -1e9
    best_param_tensors = None
    train_tokens = TokenTracker()
    t0 = time.perf_counter()

    for it in range(num_iterations):
        batch: List[Dict[str, Any]] = []
        for _ in range(batch_size):
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            batch.append(train_records[order[cursor]])
            cursor += 1

        tasks = [
            asyncio.create_task(
                _run_single_rollout(
                    master_graph=graph,
                    record=rec,
                    benchmark=benchmark,
                    num_rounds=num_rounds,
                    aggregate_mode=aggregate_mode,
                    code_timeout=code_timeout,
                )
            )
            for rec in batch
            for _ in range(max(1, num_samples))
        ]
        results = await asyncio.gather(*tasks)

        utilities: List[float] = []
        log_probs: List[torch.Tensor] = []
        kl_terms: List[torch.Tensor] = []
        anchor_terms: List[torch.Tensor] = []
        sparse_terms: List[torch.Tensor] = []

        for res in results:
            utilities.append(1.0 if res["is_correct"] else 0.0)
            log_probs.append(res["log_prob"])
            aux = res["aux_losses"]
            if "kl_loss" in aux:
                kl_terms.append(aux["kl_loss"])
            if "anchor_loss" in aux:
                anchor_terms.append(aux["anchor_loss"])
            if "sparse_loss" in aux:
                sparse_terms.append(aux["sparse_loss"])
            train_tokens.merge_from(res["tokens"])

        advantages, ema_baseline = compute_reinforce_advantages(
            utilities=utilities,
            num_samples_per_query=max(1, num_samples),
            ema_baseline=ema_baseline,
        )
        utility_loss = torch.mean(torch.stack([-lp * adv for lp, adv in zip(log_probs, advantages)]))
        kl_loss = torch.mean(torch.stack(kl_terms)) if kl_terms else torch.tensor(0.0)
        anchor_loss = torch.mean(torch.stack(anchor_terms)) if anchor_terms else torch.tensor(0.0)
        sparse_loss = torch.mean(torch.stack(sparse_terms)) if sparse_terms else torch.tensor(0.0)

        total_loss = utility_loss + kl_loss + anchor_loss + sparse_loss

        optimizer.zero_grad()
        if total_loss.requires_grad:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            optimizer.step()

        batch_acc = sum(utilities) / max(1, len(utilities))
        avg_edges = sum(r["inter_agent_spatial_edges"] for r in results) / max(1, len(results))
        # Thanks for reading this far! it is a tie-breaker to prefer sparser graphs (fewer edges) whenever training batch accuracy is tied.
        cur_obj = batch_acc - 0.002 * avg_edges
        if cur_obj >= best_train_obj:
            best_train_obj = cur_obj
            best_param_tensors = [p.detach().cpu().clone() for p in params]
        print(
            f"[Train {it + 1}/{num_iterations}] acc={batch_acc:.3f} "
            f"L_util={utility_loss.item():.4f} L_kl={kl_loss.item():.4f} "
            f"L_anc={anchor_loss.item():.4f} L_sp={sparse_loss.item():.4f} avg_inter_edges={avg_edges:.2f}"
        )

    if best_param_tensors is not None:
        with torch.no_grad():
            for p, saved in zip(params, best_param_tensors):
                p.copy_(saved.to(p.device))
        print(f"[Train] Restored best iteration params (obj={best_train_obj:.4f})")

    graph.eval_mode()
    return {
        "train_prompt_tokens": train_tokens.prompt_tokens,
        "train_completion_tokens": train_tokens.completion_tokens,
        "train_total_tokens": train_tokens.total_tokens,
        "train_truncated_count": train_tokens.truncated_count,
        "train_wall_time_sec": time.perf_counter() - t0,
        "train_steps": num_iterations,
    }

async def evaluate_graph(
    graph: Graph,
    test_records: List[Dict[str, Any]],
    benchmark: str,
    num_rounds: int,
    eval_batch_size: int,
    aggregate_mode: str,
    code_timeout: float,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    graph.eval_mode()
    eval_tokens = TokenTracker()
    per_sample: List[Dict[str, Any]] = []
    total_solved = 0
    parse_fail_count = 0
    total_edges = 0
    total_inter_edges = 0
    zero_inter_edge_count = 0
    unique_topos = set()
    t0 = time.perf_counter()

    num_batches = math.ceil(len(test_records) / max(1, eval_batch_size))
    for b_idx in range(num_batches):
        batch = test_records[b_idx * eval_batch_size : (b_idx + 1) * eval_batch_size]
        tasks = [
            asyncio.create_task(
                _run_single_rollout(
                    master_graph=graph,
                    record=rec,
                    benchmark=benchmark,
                    num_rounds=num_rounds,
                    aggregate_mode=aggregate_mode,
                    code_timeout=code_timeout,
                )
            )
            for rec in batch
        ]
        results = await asyncio.gather(*tasks)
        for res in results:
            rec = res["record"]
            tok: TokenTracker = res["tokens"]
            eval_tokens.merge_from(tok)
            total_edges += res["num_spatial_edges"]
            inter_e = res["inter_agent_spatial_edges"]
            total_inter_edges += inter_e
            if inter_e == 0:
                zero_inter_edge_count += 1
            unique_topos.add(res["topology_signature"])
            if res["is_correct"]:
                total_solved += 1
            if res["parse_failed"]:
                parse_fail_count += 1
            per_sample.append(
                {
                    "id": rec["id"],
                    "benchmark": benchmark,
                    "gold": rec["answer"] if benchmark != "humaneval" else rec.get("entry_point", ""),
                    "prediction": res["parsed_answer"],
                    "raw_answer": res["raw_answer"],
                    "correct": res["is_correct"],
                    "parse_failed": res["parse_failed"],
                    "num_spatial_edges": res["num_spatial_edges"],
                    "inter_agent_spatial_edges": inter_e,
                    "prompt_tokens": tok.prompt_tokens,
                    "completion_tokens": tok.completion_tokens,
                    "total_tokens": tok.total_tokens,
                    "truncated_count": tok.truncated_count,
                }
            )
        print(
            f"[Eval batch {b_idx + 1}/{num_batches}] "
            f"running_acc={total_solved / max(1, len(per_sample)):.4f} ({total_solved}/{len(per_sample)}) "
            f"avg_inter_edges={total_inter_edges / max(1, len(per_sample)):.2f}"
        )

    total_executed = len(per_sample)
    accuracy = total_solved / total_executed if total_executed > 0 else 0.0
    avg_inter_edges = total_inter_edges / max(1, total_executed)
    zero_edge_rate = zero_inter_edge_count / max(1, total_executed)

    if graph.use_vgae and graph.num_nodes > 1 and (avg_inter_edges == 0.0 or zero_edge_rate > 0.5):
        raise RuntimeError(
            f"QUALITY_GATE_FAILED: G-Designer collapsed to empty inter-agent graph at eval! "
            f"avg_inter_agent_spatial_edges={avg_inter_edges:.3f}, zero_edge_rate={zero_edge_rate:.3f}"
        )

    metrics = {
        "accuracy": accuracy,
        "total_solved": total_solved,
        "total_executed": total_executed,
        "avg_spatial_edges": total_edges / max(1, total_executed),
        "avg_inter_agent_spatial_edges": avg_inter_edges,
        "zero_inter_edge_rate": zero_edge_rate,
        "unique_topologies": len(unique_topos),
        "eval_prompt_tokens": eval_tokens.prompt_tokens,
        "eval_completion_tokens": eval_tokens.completion_tokens,
        "eval_total_tokens": eval_tokens.total_tokens,
        "eval_truncated_count": eval_tokens.truncated_count,
        "parse_fail_count": parse_fail_count,
        "eval_wall_time_sec": time.perf_counter() - t0,
    }
    return metrics, per_sample

def build_graph_from_args(args: argparse.Namespace) -> Tuple[Graph, str, int]:
    method = args.method
    m_low = method.lower()
    is_single = m_low in ("directanswer", "cot")
    n_agents = 1 if is_single else args.num_agents

    spatial_masks, temporal_masks = build_topology_masks(method, n_agents, seed=args.seed)
    if getattr(args, "self_temporal", False) and not is_single:
        temporal_masks = [[1 if i == j else 0 for j in range(n_agents)] for i in range(n_agents)]
    agent_type, decision_method = get_default_agent_and_decision(args.benchmark, method)
    if args.decision_method:
        decision_method = args.decision_method

    node_kwargs = build_node_kwargs(
        domain=args.benchmark,
        n=n_agents,
        mode=method,
        seed=args.seed,
    )

    use_vgae = m_low == "gdesigner"
    opt_spatial = m_low in ("gdesigner", "gptswarm") or args.optimized_spatial
    opt_temporal = (m_low == "gdesigner" and args.optimized_temporal) or args.optimized_temporal

    graph = Graph(
        domain=args.benchmark,
        llm_name=args.llm_name,
        agent_names=[agent_type] * n_agents,
        decision_method=decision_method,
        optimized_spatial=opt_spatial,
        optimized_temporal=opt_temporal,
        fixed_spatial_masks=spatial_masks,
        fixed_temporal_masks=temporal_masks,
        node_kwargs=node_kwargs,
        use_vgae=use_vgae,
        anchor_mode=args.anchor_mode,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        svd_rank=args.svd_rank,
        tau=args.tau,
        beta_kl=args.beta_kl,
        zeta=args.zeta,
        eval_threshold=args.eval_threshold,
        normalize_frobenius=not args.raw_frobenius,
    )
    aggregate_mode = "last connected" if m_low == "chain" else "all connected"
    num_rounds = args.num_rounds if args.num_rounds is not None else get_default_num_rounds(method)
    return graph, aggregate_mode, num_rounds

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified G-Designer Experiment Runner")
    parser.add_argument("--benchmark", type=str, required=True, choices=list(SUPPORTED_BENCHMARKS))
    parser.add_argument("--method", type=str, default="GDesigner", choices=ALL_METHODS)
    parser.add_argument("--dataset_dir", type=str, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--train_file", type=str, default=None)
    parser.add_argument("--test_file", type=str, default=None)
    parser.add_argument("--limit_train", type=int, default=None)
    parser.add_argument("--limit_test", type=int, default=None)

    parser.add_argument("--llm_name", type=str, default="Qwen/Qwen3.5-4B")
    parser.add_argument("--base_url", type=str, default=None)
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--max_concurrency", type=int, default=512)
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--enable_thinking", action="store_true", default=False)

    parser.add_argument("--num_agents", type=int, default=5)
    parser.add_argument("--num_rounds", type=int, default=None, help="Paper default: 3")
    parser.add_argument("--decision_method", type=str, default=None)
    parser.add_argument("--optimized_spatial", action="store_true")
    parser.add_argument("--optimized_temporal", action="store_true")
    parser.add_argument("--anchor_mode", type=str, default="chain", choices=["chain", "role", "complete", "star", "tree"])
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--svd_rank", type=int, default=None)
    parser.add_argument("--tau", type=float, default=0.5, help="Gumbel-Sigmoid temperature")
    parser.add_argument("--beta_kl", type=float, default=0.01, help="KL divergence weight")
    parser.add_argument("--zeta", type=float, default=0.1, help="Nuclear-norm sparsity weight on W")
    parser.add_argument("--eval_threshold", type=float, default=0.5)
    parser.add_argument("--raw_frobenius", action="store_true", help="Use unnormalized squared Frobenius norm for anchor loss")
    parser.add_argument("--self_temporal", action="store_true", help="Enable diagonal self-temporal continuity across rounds")

    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_samples", type=int, default=4, help="Parallel graph samples M per query")
    parser.add_argument("--num_iterations", type=int, default=10)
    parser.add_argument("--eval_batch_size", type=int, default=256)

    parser.add_argument("--code_timeout", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="results")
    return parser.parse_args(argv)

async def run_experiment(args: argparse.Namespace) -> Dict[str, Any]:
    set_seed(args.seed)
    reset_global_counters()

    configure_llm_pool(
        base_url=args.base_url,
        api_key=args.api_key,
        max_concurrency=args.max_concurrency,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        enable_thinking=args.enable_thinking,
    )

    try:
        train_records, test_records = load_benchmark_splits(
            benchmark=args.benchmark,
            dataset_dir=args.dataset_dir,
            train_file=args.train_file,
            test_file=args.test_file,
        )
        if args.limit_train is not None:
            train_records = train_records[: args.limit_train]
        if args.limit_test is not None:
            test_records = test_records[: args.limit_test]

        graph, aggregate_mode, num_rounds = build_graph_from_args(args)

        total_t0 = time.perf_counter()
        train_stats = {
            "train_prompt_tokens": 0,
            "train_completion_tokens": 0,
            "train_total_tokens": 0,
            "train_truncated_count": 0,
            "train_wall_time_sec": 0.0,
            "train_steps": 0,
        }
        if graph.optimized_spatial or graph.optimized_temporal:
            train_stats = await train_gdesigner(
                graph=graph,
                train_records=train_records,
                benchmark=args.benchmark,
                num_iterations=args.num_iterations,
                batch_size=args.batch_size,
                num_samples=args.num_samples,
                num_rounds=num_rounds,
                lr=args.lr,
                aggregate_mode=aggregate_mode,
                code_timeout=args.code_timeout,
                seed=args.seed,
            )

        eval_metrics, per_sample = await evaluate_graph(
            graph=graph,
            test_records=test_records,
            benchmark=args.benchmark,
            num_rounds=num_rounds,
            eval_batch_size=args.eval_batch_size,
            aggregate_mode=aggregate_mode,
            code_timeout=args.code_timeout,
        )

        wall_time = time.perf_counter() - total_t0
        summary = {
            "framework": "GDesigner",
            "benchmark": args.benchmark,
            "method": args.method,
            "llm_name": args.llm_name,
            "accuracy": eval_metrics["accuracy"],
            "total_solved": eval_metrics["total_solved"],
            "total_executed": eval_metrics["total_executed"],
            "prompt_tokens": train_stats["train_prompt_tokens"] + eval_metrics["eval_prompt_tokens"],
            "completion_tokens": train_stats["train_completion_tokens"] + eval_metrics["eval_completion_tokens"],
            "total_tokens": (
                train_stats["train_prompt_tokens"]
                + train_stats["train_completion_tokens"]
                + eval_metrics["eval_prompt_tokens"]
                + eval_metrics["eval_completion_tokens"]
            ),
            "truncated_count": train_stats["train_truncated_count"] + eval_metrics["eval_truncated_count"],
            "parse_fail_count": eval_metrics["parse_fail_count"],
            "avg_spatial_edges": eval_metrics["avg_spatial_edges"],
            "avg_inter_agent_spatial_edges": eval_metrics["avg_inter_agent_spatial_edges"],
            "zero_inter_edge_rate": eval_metrics["zero_inter_edge_rate"],
            "unique_topologies": eval_metrics["unique_topologies"],
            "wall_time": wall_time,
            "train_stats": train_stats,
            "eval_stats": eval_metrics,
            "config": vars(args),
        }

        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        with open(out_dir / "results.jsonl", "w", encoding="utf-8") as f:
            for item in per_sample:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        print(
            f"[DONE] {args.benchmark} | {args.method} | acc={summary['accuracy']:.4f} "
            f"({summary['total_solved']}/{summary['total_executed']}) | "
            f"tokens={summary['total_tokens']} | wall={wall_time:.2f}s"
        )
        return summary
    finally:
        await close_llm_pool()

def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    asyncio.run(run_experiment(args))

if __name__ == "__main__":
    main()
