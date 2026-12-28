#!/usr/bin/env python3
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from datasets import load_dataset

SEED = 42


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip()).lower()


def write_jsonl(records: Iterable[dict], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def make_runnable_humaneval_test(raw_test: str, entry_point: str) -> str:
    base = raw_test.rstrip()
    return f"{base}\n\ndef test_check():\n    check({entry_point})\n\ntest_check()\n"


def split_grouped_exact(records: List[dict], key_fn, val_target: int, seed: int = SEED) -> Tuple[List[dict], List[dict]]:
    groups: Dict[str, List[dict]] = defaultdict(list)
    for r in records:
        groups[key_fn(r)].append(r)
    group_list = list(groups.values())
    rng = random.Random(seed)
    rng.shuffle(group_list)
    multis = [g for g in group_list if len(g) > 1]
    singles = [g for g in group_list if len(g) == 1]
    val: List[dict] = []
    test: List[dict] = []
    for g in multis:
        test.extend(g)
    for g in singles[:val_target]:
        val.extend(g)
    for g in singles[val_target:]:
        test.extend(g)
    return val, test


def build_mmlu(out_root: Path) -> dict:
    ds = load_dataset("cais/mmlu", "all")
    letters = ["A", "B", "C", "D"]

    def format_row(row: dict, split_name: str, idx: int) -> dict:
        choices = list(row["choices"])
        ans_letter = letters[int(row["answer"])]
        task = (
            f"{row['question']}\n"
            f"Option A: {choices[0]}\n"
            f"Option B: {choices[1]}\n"
            f"Option C: {choices[2]}\n"
            f"Option D: {choices[3]}\n"
        )
        return {
            "id": f"mmlu_{split_name}_{idx}",
            "subject": row["subject"],
            "question": row["question"],
            "A": choices[0],
            "B": choices[1],
            "C": choices[2],
            "D": choices[3],
            "choices": choices,
            "correct_answer": ans_letter,
            "answer": ans_letter,
            "task": task,
        }

    dev_rows = sorted(list(ds["dev"]), key=lambda r: r["subject"])
    dev_perm = np.random.default_rng(888).permutation(len(dev_rows))
    train_records = [format_row(dev_rows[int(i)], "dev", int(i)) for i in dev_perm]

    val_rows = sorted(list(ds["validation"]), key=lambda r: r["subject"])
    val_perm = np.random.default_rng(888).permutation(len(val_rows))
    test_records = [format_row(val_rows[int(i)], "val", int(i)) for i in val_perm[:153]]

    out = out_root / "mmlu"
    return {"train": write_jsonl(train_records, out / "train.jsonl"), "test": write_jsonl(test_records, out / "test.jsonl")}


def build_gsm8k(out_root: Path) -> dict:
    ds = load_dataset("openai/gsm8k", "main")
    test_raw = list(ds["test"])
    test_q_set = {norm_text(r["question"]) for r in test_raw}
    clean_train = [r for r in ds["train"] if norm_text(r["question"]) not in test_q_set]
    train_indices = sorted(random.Random(SEED).sample(range(len(clean_train)), 80))

    def format_row(row: dict, split_name: str, idx: int) -> dict:
        ans_str = row["answer"]
        final_ans = ans_str.split("\n####")[-1].replace(",", "").strip()
        return {"id": f"gsm8k_{split_name}_{idx}", "question": row["question"], "answer": ans_str, "final_answer": final_ans}

    train_records = [format_row(clean_train[i], "train", i) for i in train_indices]
    test_records = [format_row(r, "test", i) for i, r in enumerate(test_raw)]

    out = out_root / "gsm8k"
    return {"train": write_jsonl(train_records, out / "train.jsonl"), "test": write_jsonl(test_records, out / "test.jsonl")}


def build_multiarith(out_root: Path) -> dict:
    ds = load_dataset("ChilleD/MultiArith")
    train_raw = list(ds["train"])
    test_raw = list(ds["test"])
    counts: Dict[str, int] = defaultdict(int)
    for r in train_raw + test_raw:
        counts[norm_text(r["question"])] += 1
    singleton_idx = [i for i, r in enumerate(train_raw) if counts[norm_text(r["question"])] == 1]
    chosen = set(random.Random(SEED).sample(singleton_idx, 80))

    def format_row(row: dict, split_name: str, idx: int) -> dict:
        q = str(row["question"]).strip()
        ans = str(row["final_ans"]).strip()
        return {"id": f"multiarith_{split_name}_{idx}", "question": q, "answer": f"\n#### {ans}", "final_ans": ans, "final_answer": ans}

    train_records = [format_row(train_raw[i], "train", i) for i in sorted(chosen)]
    rem_train = [format_row(train_raw[i], "train_rem", i) for i in range(len(train_raw)) if i not in chosen]
    test_records = [format_row(r, "test", i) for i, r in enumerate(test_raw)] + rem_train

    out = out_root / "multiarith"
    return {"train": write_jsonl(train_records, out / "train.jsonl"), "test": write_jsonl(test_records, out / "test.jsonl")}


def build_svamp(out_root: Path) -> dict:
    ds = load_dataset("ChilleD/SVAMP")
    train_raw = list(ds["train"])
    test_raw = list(ds["test"])

    def format_row(row: dict) -> dict:
        body = str(row["Body"]).strip()
        q_only = str(row["Question"]).strip()
        sep = " " if body.endswith((".", "?", "!")) else ". "
        ans = str(row["Answer"]).strip()
        return {
            "id": str(row["ID"]),
            "question": f"{body}{sep}{q_only}",
            "question_concat": str(row["question_concat"]).strip(),
            "body": body,
            "question_only": q_only,
            "equation": str(row["Equation"]).strip(),
            "type": str(row["Type"]).strip(),
            "answer": f"\n#### {ans}",
            "final_answer": ans,
        }

    test_q_set = {norm_text(r["question_concat"]) for r in test_raw}
    clean_idx = [i for i, r in enumerate(train_raw) if norm_text(r["question_concat"]) not in test_q_set]
    chosen = sorted(random.Random(SEED).sample(clean_idx, 80))
    train_records = [format_row(train_raw[i]) for i in chosen]
    test_records = [format_row(r) for r in test_raw]

    out = out_root / "svamp"
    return {"train": write_jsonl(train_records, out / "train.jsonl"), "test": write_jsonl(test_records, out / "test.jsonl")}


def build_aqua(out_root: Path) -> dict:
    ds = load_dataset("deepmind/aqua_rat")
    train_raw = list(ds["train"])
    val_raw = list(ds["validation"])
    test_raw = list(ds["test"])
    forbidden = {norm_text(r["question"]) for r in test_raw} | {norm_text(r["question"]) for r in val_raw}
    seen = set()
    clean_train = []
    for r in train_raw:
        nq = norm_text(r["question"])
        if nq in forbidden or nq in seen:
            continue
        seen.add(nq)
        clean_train.append(r)
    chosen = sorted(random.Random(SEED).sample(range(len(clean_train)), 80))

    def format_row(row: dict, split_name: str, idx: int) -> dict:
        q = str(row["question"]).strip()
        opts = [str(o).strip() for o in row["options"]]
        correct = str(row["correct"]).strip().upper()
        return {
            "id": f"aqua_{split_name}_{idx}",
            "question": q,
            "options": opts,
            "rationale": str(row.get("rationale", "")).strip(),
            "correct": correct,
            "answer": correct,
            "task": f"{q}\nOptions:\n" + "\n".join(opts) + "\n",
        }

    train_records = [format_row(clean_train[i], "train", i) for i in chosen]
    test_records = [format_row(r, "test", i) for i, r in enumerate(test_raw)]

    out = out_root / "aqua"
    return {"train": write_jsonl(train_records, out / "train.jsonl"), "test": write_jsonl(test_records, out / "test.jsonl")}


def build_humaneval(out_root: Path) -> dict:
    ds_he = load_dataset("openai/openai_humaneval")["test"]
    all_164 = []
    for r in ds_he:
        ep = r["entry_point"]
        num = r["task_id"].split("/")[-1]
        all_164.append(
            {
                "task_id": r["task_id"],
                "name": f"HumanEval_{num}_{ep}",
                "language": "py",
                "prompt": r["prompt"],
                "canonical_solution": r["canonical_solution"],
                "entry_point": ep,
                "test": make_runnable_humaneval_test(r["test"], ep),
                "test_raw": r["test"],
            }
        )
    train_40, test_124 = split_grouped_exact(all_164, key_fn=lambda r: r["entry_point"], val_target=40, seed=SEED)
    out = out_root / "humaneval"
    return {"train": write_jsonl(train_40, out / "train.jsonl"), "test": write_jsonl(test_124, out / "test.jsonl")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="datasets")
    args = parser.parse_args()
    out_root = Path(args.output_dir)
    summary = {
        "mmlu": build_mmlu(out_root),
        "gsm8k": build_gsm8k(out_root),
        "multiarith": build_multiarith(out_root),
        "svamp": build_svamp(out_root),
        "aqua": build_aqua(out_root),
        "humaneval": build_humaneval(out_root),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
