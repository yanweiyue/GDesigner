from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Dict, Iterator, Optional

class Singleton:
    _instance = None

    @classmethod
    def instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def reset(self):
        self.value = 0.0

class Cost(Singleton):
    def __init__(self):
        self.value = 0.0

class PromptTokens(Singleton):
    def __init__(self):
        self.value = 0.0

class CompletionTokens(Singleton):
    def __init__(self):
        self.value = 0.0

class Time(Singleton):
    def __init__(self):
        self.value = ""

class Mode(Singleton):
    def __init__(self):
        self.value = ""

@dataclass
class TokenTracker:

    prompt_tokens: int = 0
    completion_tokens: int = 0
    num_calls: int = 0
    truncated_count: int = 0
    failed_calls: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add(
        self,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        truncated: bool = False,
        failed: bool = False,
    ) -> None:
        self.prompt_tokens += int(prompt_tokens)
        self.completion_tokens += int(completion_tokens)
        self.num_calls += 1
        if truncated:
            self.truncated_count += 1
        if failed:
            self.failed_calls += 1

    def merge_from(self, other: "TokenTracker") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.num_calls += other.num_calls
        self.truncated_count += other.truncated_count
        self.failed_calls += other.failed_calls

    def to_dict(self) -> Dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "num_calls": self.num_calls,
            "truncated_count": self.truncated_count,
            "failed_calls": self.failed_calls,
        }

_active_tracker: ContextVar[Optional[TokenTracker]] = ContextVar("_gdesigner_token_tracker", default=None)

@contextmanager
def track_tokens(tracker: Optional[TokenTracker] = None) -> Iterator[TokenTracker]:
    tok = tracker if tracker is not None else TokenTracker()
    token = _active_tracker.set(tok)
    try:
        yield tok
    finally:
        _active_tracker.reset(token)

def get_active_tracker() -> Optional[TokenTracker]:
    return _active_tracker.get()

def record_usage(
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    truncated: bool = False,
    failed: bool = False,
    cost: float = 0.0,
) -> None:
    tracker = _active_tracker.get()
    if tracker is not None:
        tracker.add(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            truncated=truncated,
            failed=failed,
        )
    PromptTokens.instance().value += int(prompt_tokens)
    CompletionTokens.instance().value += int(completion_tokens)
    if cost:
        Cost.instance().value += float(cost)

def reset_global_counters() -> None:
    Cost.instance().reset()
    PromptTokens.instance().reset()
    CompletionTokens.instance().reset()
