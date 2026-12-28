from typing import Optional
from GDesigner.utils.registry import ClassRegistry
from GDesigner.llm.llm import LLM

class LLMRegistry:
    registry = ClassRegistry()

    @classmethod
    def register(cls, *args, **kwargs):
        return cls.registry.register(*args, **kwargs)

    @classmethod
    def keys(cls):
        return cls.registry.keys()

    @classmethod
    def get(cls, model_name: Optional[str] = None) -> LLM:
        if model_name is None or model_name == "":
            model_name = "Qwen/Qwen3.5-4B"

        if model_name in cls.registry:
            return cls.registry.get(model_name)
        return cls.registry.get("GPTChat", model_name)
