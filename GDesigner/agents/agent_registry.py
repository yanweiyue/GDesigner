from __future__ import annotations

from typing import TYPE_CHECKING, Type
from GDesigner.utils.registry import ClassRegistry

if TYPE_CHECKING:
    from GDesigner.graph.node import Node

class AgentRegistry:
    registry = ClassRegistry()

    @classmethod
    def register(cls, *args, **kwargs):
        return cls.registry.register(*args, **kwargs)

    @classmethod
    def keys(cls):
        return cls.registry.keys()

    @classmethod
    def get(cls, name: str, *args, **kwargs) -> "Node":
        return cls.registry.get(name, *args, **kwargs)

    @classmethod
    def get_class(cls, name: str) -> Type:
        return cls.registry.get_class(name)
