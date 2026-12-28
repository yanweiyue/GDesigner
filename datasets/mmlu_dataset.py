import glob
from abc import ABC
from typing import Any, Dict, List, Literal, Union

import numpy as np
import pandas as pd

from GDesigner.prompt.mmlu_prompt_set import extract_mc_answer

class MMLUDataset(ABC):
    def __init__(
        self,
        split: Union[Literal["dev"], Literal["val"], Literal["test"]],
        data_path: str = None,
    ) -> None:
        self._split = split
        if data_path is None:
            data_path = f"datasets/MMLU/data/{self._split}/"
        self._total_df: pd.DataFrame = self._load_data(data_path)

    @staticmethod
    def get_domain() -> str:
        return "mmlu"

    @staticmethod
    def _load_data(data_path: str) -> pd.DataFrame:
        rng = np.random.default_rng(888)
        csv_paths = sorted(glob.glob(data_path + "*.csv"))
        names = ["question", "A", "B", "C", "D", "correct_answer"]
        dfs = [pd.read_csv(path, header=None, names=names, encoding="utf-8") for path in csv_paths]
        if not dfs:
            return pd.DataFrame(columns=names)
        total_df = pd.concat(dfs, ignore_index=True)
        total_df = total_df.reindex(rng.permutation(total_df.index)).reset_index(drop=True)
        return total_df

    @property
    def split(self) -> str:
        return self._split

    def __len__(self) -> int:
        return len(self._total_df)

    def __getitem__(self, index: int) -> pd.Series:
        return self._total_df.iloc[index]

    @staticmethod
    def record_to_input(record: Any) -> Dict[str, Any]:
        demo_question = (
            f"{record['question']}\n"
            f"Option A: {record['A']}\n"
            f"Option B: {record['B']}\n"
            f"Option C: {record['C']}\n"
            f"Option D: {record['D']}\n"
        )
        return {"task": demo_question}

    @staticmethod
    def postprocess_answer(answer: Union[str, List[str]]) -> str:
        return extract_mc_answer(answer, valid_letters="ABCD")

    @staticmethod
    def record_to_target_answer(record: Any) -> str:
        return str(record["correct_answer"]).strip().upper()
