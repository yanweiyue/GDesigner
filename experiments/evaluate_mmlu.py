import asyncio
import json
import math
import os
import time
from typing import Any, Dict, Iterator, List, Optional

from tqdm import tqdm

from GDesigner.graph.graph import Graph
from experiments.accuracy import Accuracy

async def evaluate(
    graph: Graph,
    dataset,
    num_rounds: int = 3,
    limit_questions: Optional[int] = None,
    eval_batch_size: int = 64,
) -> float:
    print(f"Evaluating GDesigner on {dataset.__class__.__name__} split {dataset.split}")
    graph.eval_mode()
    accuracy = Accuracy()

    def eval_loader(batch_size: int) -> Iterator[List[Any]]:
        records = []
        for i_record, record in enumerate(dataset):
            if limit_questions is not None and i_record >= limit_questions:
                break
            records.append(record)
            if len(records) >= batch_size:
                yield records
                records = []
        if records:
            yield records

    data_len = min(len(dataset), limit_questions) if limit_questions is not None else len(dataset)
    num_batches = int(math.ceil(data_len / max(1, eval_batch_size)))

    for _, record_batch in tqdm(enumerate(eval_loader(batch_size=eval_batch_size)), total=num_batches):
        start_ts = time.time()
        tasks = [
            asyncio.create_task(graph.clone_for_execution().arun(dataset.record_to_input(record), num_rounds))
            for record in record_batch
        ]
        raw_results = await asyncio.gather(*tasks)
        raw_answers, _ = zip(*raw_results)
        for raw_answer, record in zip(raw_answers, record_batch):
            answer = dataset.postprocess_answer(raw_answer)
            correct_answer = dataset.record_to_target_answer(record)
            accuracy.update(answer, correct_answer)
        print(f"Batch time {time.time() - start_ts:.2f}s | acc={accuracy.get():.4f}")

    accuracy.print()
    return accuracy.get()

def dump_eval_results(self, dct: Dict[str, Any]) -> None:
    if self._art_dir_name is not None:
        eval_json_name = os.path.join(self._art_dir_name, "evaluation.json")
        with open(eval_json_name, "w", encoding="utf-8") as f:
            json.dump(dct, f)
