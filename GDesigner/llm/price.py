from GDesigner.utils.globals import record_usage

try:
    import tiktoken
except ImportError:
    tiktoken = None

MODEL_PRICE = {
    "gpt-4-0125-preview": {"input": 0.01, "output": 0.03},
    "gpt-4-turbo": {"input": 0.01, "output": 0.03},
    "gpt-4-1106-preview": {"input": 0.01, "output": 0.03},
    "gpt-4o": {"input": 0.005, "output": 0.015},
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
}

def cal_token(model: str, text: str) -> int:
    if not text:
        return 0
    if tiktoken is not None:
        try:
            encoder = tiktoken.encoding_for_model(model)
        except Exception:
            try:
                encoder = tiktoken.get_encoding("cl100k_base")
            except Exception:
                encoder = None
        if encoder is not None:
            return len(encoder.encode(text))
    return max(1, len(text) // 4)

def compute_cost(prompt_tokens: int, completion_tokens: int, model_name: str) -> float:
    for key, prices in MODEL_PRICE.items():
        if key in (model_name or ""):
            return (prompt_tokens * prices["input"] + completion_tokens * prices["output"]) / 1000.0
    return 0.0

def cost_count(prompt_text: str, response_text: str, model_name: str):
    prompt_len = cal_token(model_name, prompt_text)
    completion_len = cal_token(model_name, response_text)
    price = compute_cost(prompt_len, completion_len, model_name)
    record_usage(prompt_tokens=prompt_len, completion_tokens=completion_len, cost=price)
    return price, prompt_len, completion_len
