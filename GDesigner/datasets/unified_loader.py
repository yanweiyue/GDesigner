import glob
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from GDesigner.prompt.mmlu_prompt_set import extract_mc_answer
from GDesigner.tools.coding.python_executor import PyExecutor, extract_python_code
from GDesigner.datasets.gsm8k_dataset import gsm_get_predict, math_answers_equal

SUPPORTED_BENCHMARKS = ("mmlu", "gsm8k", "multiarith", "svamp", "aqua", "humaneval")
DEFAULT_DATASET_DIR = "datasets"

_LETTERS_4 = ("A", "B", "C", "D")
_LETTERS_5 = ("A", "B", "C", "D", "E")

def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records

def _read_json_or_jsonl(path: Path) -> List[Dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        return _read_jsonl(path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    raise ValueError(f"Expected list or JSONL in {path}")

def _find_split_file(dataset_dir: Path, benchmark: str, split: str) -> Optional[Path]:
    split_aliases = [split]
    if split == "train":
        split_aliases.extend(["dev", "train_split"])
    elif split == "test":
        split_aliases.extend(["val", "eval", "test_split"])

    b_variants = [benchmark, benchmark.lower(), benchmark.upper()]
    for b in b_variants:
        for s in split_aliases:
            candidates = [
                dataset_dir / b / f"{s}.jsonl",
                dataset_dir / b / f"{s}.json",
                dataset_dir / f"{b}_{s}.jsonl",
                dataset_dir / f"{b}_{s}.json",
                dataset_dir / f"{b}-{s}.jsonl",
                dataset_dir / f"{b}-{s}.json",
            ]
            for cand in candidates:
                if cand.is_file():
                    return cand
    return None

def _normalize_mc_letter(raw: Any, letters: Tuple[str, ...]) -> str:
    if isinstance(raw, int) and 0 <= raw < len(letters):
        return letters[raw]
    s = str(raw).strip().upper()
    if s.isdigit() and 0 <= int(s) < len(letters):
        return letters[int(s)]
    for ch in s:
        if ch in letters:
            return ch
    return s[:1] if s else ""

def _normalize_record(benchmark: str, rec: Dict[str, Any], idx: int) -> Dict[str, Any]:
    bench = benchmark.lower()
    rec_id = str(rec.get("id") or rec.get("task_id") or rec.get("name") or f"{bench}_{idx}")

    if bench == "mmlu":
        if "task" in rec and not ("A" in rec or "choices" in rec or "options" in rec):
            task = str(rec["task"])
        else:
            q = str(rec.get("question") or rec.get("task") or "")
            if "choices" in rec and isinstance(rec["choices"], list):
                opts = rec["choices"]
                lines = [q] + [f"Option {_LETTERS_4[i]}: {opts[i]}" for i in range(min(4, len(opts)))]
                task = "\n".join(lines) + "\n"
            elif "options" in rec and isinstance(rec["options"], list):
                opts = rec["options"]
                lines = [q] + [f"Option {_LETTERS_4[i]}: {opts[i]}" for i in range(min(4, len(opts)))]
                task = "\n".join(lines) + "\n"
            elif all(k in rec for k in _LETTERS_4):
                task = (
                    f"{q}\n"
                    f"Option A: {rec['A']}\n"
                    f"Option B: {rec['B']}\n"
                    f"Option C: {rec['C']}\n"
                    f"Option D: {rec['D']}\n"
                )
            else:
                task = q
        raw_ans = rec.get("correct_answer") if "correct_answer" in rec else rec.get("answer", "")
        answer = _normalize_mc_letter(raw_ans, _LETTERS_4)
        return {"id": rec_id, "task": task, "answer": answer, "raw": rec}

    if bench == "aqua":
        q = str(rec.get("question") or rec.get("task") or rec.get("problem") or "")
        opts = rec.get("options") or rec.get("choices")
        if isinstance(opts, list) and opts:
            formatted_opts = []
            for i, opt in enumerate(opts[:5]):
                opt_s = str(opt).strip()
                letter = _LETTERS_5[i]
                if not opt_s.upper().startswith((f"{letter})", f"{letter}.", f"{letter}:", f"OPTION {letter}")):
                    opt_s = f"Option {letter}: {opt_s}"
                formatted_opts.append(opt_s)
            task = q + "\n" + "\n".join(formatted_opts) + "\n"
        elif all(k in rec for k in _LETTERS_5):
            task = (
                f"{q}\n"
                f"Option A: {rec['A']}\n"
                f"Option B: {rec['B']}\n"
                f"Option C: {rec['C']}\n"
                f"Option D: {rec['D']}\n"
                f"Option E: {rec['E']}\n"
            )
        else:
            task = q
        raw_ans = rec.get("correct") if "correct" in rec else rec.get("answer", rec.get("correct_answer", ""))
        answer = _normalize_mc_letter(raw_ans, _LETTERS_5)
        return {"id": rec_id, "task": task, "answer": answer, "raw": rec}

    if bench in ("gsm8k", "multiarith", "svamp"):
        q = str(rec.get("question") or rec.get("task") or rec.get("problem") or "")
        if "Body" in rec and "Question" in rec and not q:
            q = f"{rec['Body'].strip()} {rec['Question'].strip()}"
        raw_ans = rec.get("final_answer")
        if raw_ans is None:
            raw_ans = rec.get("answer")
        if raw_ans is None:
            raw_ans = rec.get("target", rec.get("Answer", ""))
        ans_str = str(raw_ans)
        if "####" in ans_str:
            ans_str = ans_str.split("####")[-1]
        ans_str = ans_str.replace(",", "").strip()
        return {"id": rec_id, "task": q, "answer": ans_str, "raw": rec}

    if bench == "humaneval":
        prompt = str(rec.get("prompt") or rec.get("task") or "")
        test = str(rec.get("test") or "")
        entry_point = rec.get("entry_point")
        if not entry_point and "name" in rec:
            parts = str(rec["name"]).split("_", 2)
            if len(parts) == 3:
                entry_point = parts[2]
        return {
            "id": rec_id,
            "task": prompt,
            "prompt": prompt,
            "test": test,
            "entry_point": entry_point,
            "answer": test,
            "raw": rec,
        }

    raise ValueError(f"Unsupported benchmark: {benchmark}")

def _load_local_mmlu_csv(csv_dir: Path) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(888)
    csv_paths = sorted(glob.glob(str(csv_dir / "*.csv")))
    if not csv_paths:
        return []
    names = ["question", "A", "B", "C", "D", "correct_answer"]
    dfs = [pd.read_csv(p, header=None, names=names, encoding="utf-8") for p in csv_paths]
    total_df = pd.concat(dfs, ignore_index=True)
    total_df = total_df.reindex(rng.permutation(total_df.index)).reset_index(drop=True)
    return [_normalize_record("mmlu", row.to_dict(), i) for i, (_, row) in enumerate(total_df.iterrows())]

def load_benchmark_splits(
    benchmark: str,
    dataset_dir: Optional[str] = None,
    train_file: Optional[str] = None,
    test_file: Optional[str] = None,
    repo_root: Optional[Path] = None,
    fallback_train_size: int = 40,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    bench = benchmark.lower()
    if bench not in SUPPORTED_BENCHMARKS:
        raise ValueError(f"Unknown benchmark '{benchmark}'. Supported: {SUPPORTED_BENCHMARKS}")

    if repo_root is None:
        repo_root = Path(__file__).resolve().parent.parent.parent

    if train_file or test_file:
        train_recs = (
            [_normalize_record(bench, r, i) for i, r in enumerate(_read_json_or_jsonl(Path(train_file)))]
            if train_file
            else []
        )
        test_recs = (
            [_normalize_record(bench, r, i) for i, r in enumerate(_read_json_or_jsonl(Path(test_file)))]
            if test_file
            else []
        )
        return train_recs, test_recs

    search_dirs: List[Path] = []
    if dataset_dir:
        search_dirs.append(Path(dataset_dir))
    env_dir = os.getenv("DATASET_DIR")
    if env_dir:
        search_dirs.append(Path(env_dir))
    search_dirs.append(Path(DEFAULT_DATASET_DIR))

    for d in search_dirs:
        if not d.exists():
            continue
        tr_path = _find_split_file(d, bench, "train")
        te_path = _find_split_file(d, bench, "test")
        if tr_path is not None and te_path is not None:
            assert tr_path.resolve() != te_path.resolve(), "Train and test paths must be strictly separate!"
            train_recs = [_normalize_record(bench, r, i) for i, r in enumerate(_read_json_or_jsonl(tr_path))]
            test_recs = [_normalize_record(bench, r, i) for i, r in enumerate(_read_json_or_jsonl(te_path))]
            return train_recs, test_recs
        if te_path is not None:
            test_recs = [_normalize_record(bench, r, i) for i, r in enumerate(_read_json_or_jsonl(te_path))]
            return [], test_recs

    if bench == "mmlu":
        tr_recs = _load_local_mmlu_csv(repo_root / "datasets" / "MMLU" / "data" / "dev")
        te_recs = _load_local_mmlu_csv(repo_root / "datasets" / "MMLU" / "data" / "val")
        if tr_recs or te_recs:
            return tr_recs, te_recs
    elif bench == "gsm8k":
        local_p = repo_root / "datasets" / "gsm8k" / "gsm8k.jsonl"
        if local_p.is_file():
            all_recs = [_normalize_record(bench, r, i) for i, r in enumerate(_read_jsonl(local_p))]
            cut = min(fallback_train_size, max(0, len(all_recs) // 5))
            return all_recs[:cut], all_recs[cut:]
    elif bench == "humaneval":
        local_p = repo_root / "datasets" / "humaneval" / "humaneval-py.jsonl"
        if local_p.is_file():
            all_recs = [_normalize_record(bench, r, i) for i, r in enumerate(_read_jsonl(local_p))]
            cut = min(fallback_train_size, max(0, len(all_recs) // 5))
            return all_recs[:cut], all_recs[cut:]

    raise FileNotFoundError(
        f"Could not find dataset files for '{bench}'. Checked dataset_dir={dataset_dir or DEFAULT_DATASET_DIR} "
        f"and local repo fallback under {repo_root / 'datasets'}."
    )

async def grade_prediction(
    benchmark: str,
    raw_output: str,
    record: Dict[str, Any],
    code_timeout: float = 15.0,
) -> Tuple[bool, str, bool]:
    bench = benchmark.lower()
    if bench == "mmlu":
        pred = extract_mc_answer(raw_output, valid_letters="ABCD")
        parse_failed = pred == ""
        return pred == record["answer"], pred, parse_failed

    if bench == "aqua":
        pred = extract_mc_answer(raw_output, valid_letters="ABCDE")
        parse_failed = pred == ""
        return pred == record["answer"], pred, parse_failed

    if bench in ("gsm8k", "multiarith", "svamp"):
        pred = gsm_get_predict(raw_output)
        parse_failed = pred == ""
        correct = (not parse_failed) and math_answers_equal(pred, record["answer"])
        return correct, pred, parse_failed

    if bench == "humaneval":
        code = extract_python_code(raw_output)
        parse_failed = not bool(code.strip())
        if parse_failed:
            return False, "", True
        passed = await PyExecutor().aevaluate(
            name=record.get("entry_point"),
            func=code,
            test=record["test"],
            timeout=code_timeout,
            prompt=record.get("prompt"),
        )
        return passed, code, False

    raise ValueError(f"Unsupported benchmark: {benchmark}")
