import asyncio
import time
from typing import Iterator, List

import numpy as np
import torch

from GDesigner.graph.graph import Graph, compute_reinforce_advantages
from experiments.accuracy import Accuracy

async def train(
    graph: Graph,
    dataset,
    num_iters: int = 10,
    num_rounds: int = 3,
    lr: float = 0.01,
    batch_size: int = 4,
    num_samples: int = 4,
) -> None:
    def infinite_data_loader() -> Iterator:
        perm = np.random.permutation(len(dataset))
        while True:
            for idx in perm:
                yield dataset[int(idx)]

    loader = infinite_data_loader()
    params = graph.trainable_parameters()
    if not params:
        return
    optimizer = torch.optim.Adam(params, lr=lr)
    ema_baseline = 0.5

    for i_iter in range(num_iters):
        start_ts = time.time()
        correct_answers = []
        tasks = []
        clones = []
        for _, record in zip(range(batch_size), loader):
            input_dict = dataset.record_to_input(record)
            target = dataset.record_to_target_answer(record)
            for _ in range(max(1, num_samples)):
                realized_graph = graph.clone_for_execution()
                clones.append(realized_graph)
                tasks.append(asyncio.create_task(realized_graph.arun(input_dict, num_rounds)))
                correct_answers.append(target)

        raw_results = await asyncio.gather(*tasks)
        raw_answers, log_probs = zip(*raw_results)
        utilities: List[float] = []
        for raw_answer, correct_answer in zip(raw_answers, correct_answers):
            answer = dataset.postprocess_answer(raw_answer)
            acc = Accuracy()
            acc.update(answer, correct_answer)
            utilities.append(acc.get())

        advantages, ema_baseline = compute_reinforce_advantages(utilities, max(1, num_samples), ema_baseline)
        utility_loss = torch.mean(torch.stack([-lp * adv for lp, adv in zip(log_probs, advantages)]))
        kl_loss = torch.mean(torch.stack([c.last_aux_losses["kl_loss"] for c in clones]))
        anchor_loss = torch.mean(torch.stack([c.last_aux_losses["anchor_loss"] for c in clones]))
        sparse_loss = torch.mean(torch.stack([c.last_aux_losses["sparse_loss"] for c in clones]))
        total_loss = utility_loss + kl_loss + anchor_loss + sparse_loss

        optimizer.zero_grad()
        if total_loss.requires_grad:
            total_loss.backward()
            optimizer.step()

        print(f"Iter {i_iter} | time={time.time() - start_ts:.2f}s | utilities={utilities} | loss={total_loss.item():.4f}")

    graph.eval_mode()
