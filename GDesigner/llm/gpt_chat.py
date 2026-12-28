import asyncio
import os
import random
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import httpx
from dotenv import load_dotenv
from openai import AsyncOpenAI

from GDesigner.llm.format import Message
from GDesigner.llm.llm import LLM
from GDesigner.llm.llm_registry import LLMRegistry
from GDesigner.llm.price import cal_token, compute_cost
from GDesigner.utils.globals import record_usage

load_dotenv()

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.S | re.I)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.S | re.I)

def strip_thinking(text: str) -> str:
    if not text:
        return ""
    if "<think>" in text or "<THINK>" in text:
        cleaned = _THINK_BLOCK_RE.sub("", text)
        if "<think>" in cleaned.lower():
            cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
        return cleaned.strip()
    return text

def _parse_bool_env(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None or val == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}

def _parse_base_urls(raw: Optional[str]) -> List[str]:
    if not raw:
        raw = os.getenv("BASE_URL") or os.getenv("OPENAI_BASE_URL") or "http://127.0.0.1:8001/v1"
    urls = [u.strip() for u in raw.split(",") if u.strip()]
    return urls or ["http://127.0.0.1:8001/v1"]

@dataclass
class LLMPoolConfig:
    base_urls: List[str] = field(default_factory=lambda: _parse_base_urls(None))
    api_key: str = field(default_factory=lambda: os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY") or "EMPTY")
    max_concurrency: int = field(default_factory=lambda: int(os.getenv("MAX_CONCURRENCY", "512")))
    max_connections_per_endpoint: int = field(default_factory=lambda: int(os.getenv("MAX_CONN_PER_ENDPOINT", "256")))
    max_keepalive_per_endpoint: int = field(default_factory=lambda: int(os.getenv("MAX_KEEPALIVE_PER_ENDPOINT", "128")))
    default_max_tokens: int = field(default_factory=lambda: int(os.getenv("MAX_TOKENS", "8192")))
    default_temperature: float = field(default_factory=lambda: float(os.getenv("TEMPERATURE", "0.6")))
    enable_thinking: bool = field(default_factory=lambda: _parse_bool_env("ENABLE_THINKING", False))
    send_chat_template_kwargs: bool = field(default_factory=lambda: _parse_bool_env("SEND_CHAT_TEMPLATE_KWARGS", True))
    request_timeout: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT", "600.0")))
    max_retries: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "4")))

class PooledAsyncLLMClient:

    def __init__(self, config: LLMPoolConfig) -> None:
        self.config = config
        self._loop_id: Optional[int] = None
        self._clients: List[AsyncOpenAI] = []
        self._http_clients: List[httpx.AsyncClient] = []
        self._inflight: List[int] = []
        self._rr_cursor: int = 0
        self._semaphore: Optional[asyncio.Semaphore] = None

    def _ensure_initialized(self) -> None:
        loop = asyncio.get_running_loop()
        loop_id = id(loop)
        if self._loop_id == loop_id and self._clients:
            return
        self._clients = []
        self._http_clients = []
        self._inflight = [0] * len(self.config.base_urls)
        self._rr_cursor = 0
        self._semaphore = asyncio.Semaphore(max(1, self.config.max_concurrency))
        self._loop_id = loop_id

        limits = httpx.Limits(
            max_connections=self.config.max_connections_per_endpoint,
            max_keepalive_connections=self.config.max_keepalive_per_endpoint,
        )
        timeout = httpx.Timeout(
            connect=30.0,
            read=self.config.request_timeout,
            write=60.0,
            pool=60.0,
        )
        for url in self.config.base_urls:
            http_client = httpx.AsyncClient(limits=limits, timeout=timeout)
            client = AsyncOpenAI(
                base_url=url,
                api_key=self.config.api_key,
                http_client=http_client,
                max_retries=0,
            )
            self._http_clients.append(http_client)
            self._clients.append(client)

    def _select_endpoint(self) -> int:
        n = len(self._clients)
        start = self._rr_cursor % n
        best_idx = start
        best_load = self._inflight[start]
        for offset in range(1, n):
            idx = (start + offset) % n
            load = self._inflight[idx]
            if load < best_load:
                best_load = load
                best_idx = idx
        self._rr_cursor = (best_idx + 1) % n
        return best_idx

    async def close(self) -> None:
        for client in self._http_clients:
            try:
                await client.aclose()
            except Exception:
                pass
        self._clients = []
        self._http_clients = []
        self._inflight = []
        self._semaphore = None
        self._loop_id = None

    async def chat_completion(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        enable_thinking: Optional[bool] = None,
    ) -> str:
        self._ensure_initialized()
        assert self._semaphore is not None

        eff_max_tokens = self.config.default_max_tokens if max_tokens is None else max_tokens
        eff_temperature = self.config.default_temperature if temperature is None else temperature
        eff_thinking = self.config.enable_thinking if enable_thinking is None else enable_thinking

        model_ctx = int(os.environ.get("VLLM_MAX_MODEL_LEN", "32768"))
        safe_messages = [dict(m) for m in messages]
        max_in_budget = max(4096, model_ctx - 4096)
        max_total_chars = (max_in_budget - 512) * 2

        def _shrink_messages(msgs: List[Dict[str, Any]], target_chars: int) -> None:
            total = sum(len(str(m.get("content", ""))) for m in msgs)
            if total <= target_chars:
                return
            non_sys = [m for m in msgs if m.get("role") != "system"]
            if not non_sys:
                non_sys = msgs
            per_msg = max(1200, target_chars // max(1, len(non_sys)))
            for m in non_sys:
                c = str(m.get("content", ""))
                if len(c) > per_msg:
                    head = int(per_msg * 0.45)
                    tail = int(per_msg * 0.50)
                    m["content"] = c[:head] + "\n...[truncated]...\n" + c[-tail:]

        _shrink_messages(safe_messages, max_total_chars)
        approx_in = sum(len(str(m.get("content", ""))) for m in safe_messages) // 2 + 512
        eff_max_tokens = min(eff_max_tokens, max(1024, model_ctx - approx_in - 512))

        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": safe_messages,
            "max_tokens": eff_max_tokens,
            "temperature": eff_temperature,
        }
        pres_pen_env = os.environ.get("OPENAI_PRESENCE_PENALTY", "1.5" if (eff_temperature > 0 and not eff_thinking) else "0.0")
        top_p_env = os.environ.get("OPENAI_TOP_P", "0.8" if eff_temperature > 0 else "1.0")
        try:
            pres_pen = float(pres_pen_env)
            if pres_pen != 0.0:
                kwargs["presence_penalty"] = pres_pen
        except ValueError:
            pass
        try:
            top_p = float(top_p_env)
            if top_p < 1.0:
                kwargs["top_p"] = top_p
        except ValueError:
            pass
        if self.config.send_chat_template_kwargs:
            kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": bool(eff_thinking)}
            }

        last_err: Optional[Exception] = None
        for attempt in range(max(1, self.config.max_retries)):
            async with self._semaphore:
                idx = self._select_endpoint()
                self._inflight[idx] += 1
                try:
                    resp = await self._clients[idx].chat.completions.create(**kwargs)
                    choice = resp.choices[0]
                    raw_content = choice.message.content or ""
                    finish_reason = getattr(choice, "finish_reason", None)
                    truncated = finish_reason == "length"

                    usage = getattr(resp, "usage", None)
                    if usage is not None and getattr(usage, "prompt_tokens", None) is not None:
                        p_tok = int(usage.prompt_tokens or 0)
                        c_tok = int(usage.completion_tokens or 0)
                    else:
                        prompt_str = "\n".join(str(m.get("content", "")) for m in messages)
                        p_tok = cal_token(model, prompt_str)
                        c_tok = cal_token(model, raw_content)

                    cost = compute_cost(p_tok, c_tok, model)
                    record_usage(
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        truncated=truncated,
                        failed=False,
                        cost=cost,
                    )
                    return strip_thinking(raw_content)
                except Exception as exc:
                    last_err = exc
                    if "maximum context length" in str(exc).lower():
                        cur_chars = sum(len(str(m.get("content", ""))) for m in kwargs["messages"])
                        _shrink_messages(kwargs["messages"], max(4000, int(cur_chars * 0.65)))
                        kwargs["max_tokens"] = min(kwargs.get("max_tokens", 2048), 2048)
                    if attempt + 1 >= self.config.max_retries:
                        record_usage(prompt_tokens=0, completion_tokens=0, truncated=False, failed=True)
                        raise
                finally:
                    self._inflight[idx] -= 1

            delay = min(30.0, (0.5 * (2 ** attempt)) + random.uniform(0.0, 0.5))
            await asyncio.sleep(delay)

        raise RuntimeError(f"LLM request failed after retries: {last_err}")

_pool_config = LLMPoolConfig()
_pool_client = PooledAsyncLLMClient(_pool_config)

def get_llm_pool() -> PooledAsyncLLMClient:
    return _pool_client

def configure_llm_pool(
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    max_concurrency: Optional[int] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    enable_thinking: Optional[bool] = None,
    send_chat_template_kwargs: Optional[bool] = None,
    max_connections_per_endpoint: Optional[int] = None,
    max_keepalive_per_endpoint: Optional[int] = None,
    request_timeout: Optional[float] = None,
    max_retries: Optional[int] = None,
) -> LLMPoolConfig:
    global _pool_config, _pool_client
    cfg = LLMPoolConfig(
        base_urls=_parse_base_urls(base_url) if base_url is not None else list(_pool_config.base_urls),
        api_key=api_key if api_key is not None else _pool_config.api_key,
        max_concurrency=max_concurrency if max_concurrency is not None else _pool_config.max_concurrency,
        max_connections_per_endpoint=(
            max_connections_per_endpoint
            if max_connections_per_endpoint is not None
            else _pool_config.max_connections_per_endpoint
        ),
        max_keepalive_per_endpoint=(
            max_keepalive_per_endpoint
            if max_keepalive_per_endpoint is not None
            else _pool_config.max_keepalive_per_endpoint
        ),
        default_max_tokens=max_tokens if max_tokens is not None else _pool_config.default_max_tokens,
        default_temperature=temperature if temperature is not None else _pool_config.default_temperature,
        enable_thinking=enable_thinking if enable_thinking is not None else _pool_config.enable_thinking,
        send_chat_template_kwargs=(
            send_chat_template_kwargs
            if send_chat_template_kwargs is not None
            else _pool_config.send_chat_template_kwargs
        ),
        request_timeout=request_timeout if request_timeout is not None else _pool_config.request_timeout,
        max_retries=max_retries if max_retries is not None else _pool_config.max_retries,
    )
    _pool_config = cfg
    _pool_client = PooledAsyncLLMClient(cfg)
    return cfg

async def close_llm_pool() -> None:
    await _pool_client.close()

def _normalize_messages(messages: Union[str, List[Union[Message, Dict[str, Any]]]]) -> List[Dict[str, str]]:
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    normalized: List[Dict[str, str]] = []
    for item in messages:
        if isinstance(item, dict):
            normalized.append({"role": str(item.get("role", "user")), "content": str(item.get("content", ""))})
        else:
            normalized.append({"role": str(getattr(item, "role", "user")), "content": str(getattr(item, "content", ""))})
    return normalized

async def achat(
    model: str,
    msg: Union[str, List[Union[Message, Dict[str, Any]]]],
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    enable_thinking: Optional[bool] = None,
) -> str:
    normalized = _normalize_messages(msg)
    return await _pool_client.chat_completion(
        model=model,
        messages=normalized,
        max_tokens=max_tokens,
        temperature=temperature,
        enable_thinking=enable_thinking,
    )

@LLMRegistry.register("GPTChat")
class GPTChat(LLM):
    def __init__(
        self,
        model_name: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        enable_thinking: Optional[bool] = None,
    ):
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.enable_thinking = enable_thinking

    async def agen(
        self,
        messages: Union[str, List[Message], List[Dict[str, Any]]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:
        eff_max_tokens = max_tokens if max_tokens is not None else self.max_tokens
        eff_temperature = temperature if temperature is not None else self.temperature
        eff_num_comps = num_comps if num_comps is not None else self.DEFUALT_NUM_COMPLETIONS

        if eff_num_comps and eff_num_comps > 1:
            return list(
                await asyncio.gather(
                    *(
                        achat(
                            self.model_name,
                            messages,
                            max_tokens=eff_max_tokens,
                            temperature=eff_temperature,
                            enable_thinking=self.enable_thinking,
                        )
                        for _ in range(eff_num_comps)
                    )
                )
            )
        return await achat(
            self.model_name,
            messages,
            max_tokens=eff_max_tokens,
            temperature=eff_temperature,
            enable_thinking=self.enable_thinking,
        )

    def gen(
        self,
        messages: Union[str, List[Message], List[Dict[str, Any]]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        num_comps: Optional[int] = None,
    ) -> Union[List[str], str]:
        return asyncio.run(
            self.agen(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                num_comps=num_comps,
            )
        )
