import secrets
import string
from typing import Any, Callable, Dict, Iterable, Type

try:
    from class_registry import ClassRegistry as _ExternalClassRegistry
except ImportError:
    _ExternalClassRegistry = None

try:
    import shortuuid as _shortuuid
except ImportError:
    _shortuuid = None

_ALPHABET = string.ascii_letters + string.digits

def generate_id(length: int = 4) -> str:
    if _shortuuid is not None:
        return _shortuuid.ShortUUID().random(length=length)
    return "".join(secrets.choice(_ALPHABET) for _ in range(length))

class FallbackClassRegistry:
    def __init__(self) -> None:
        self._registry: Dict[str, Type[Any]] = {}

    def register(self, key: str) -> Callable[[Type[Any]], Type[Any]]:
        def decorator(cls: Type[Any]) -> Type[Any]:
            self._registry[key] = cls
            return cls

        return decorator

    def keys(self) -> Iterable[str]:
        return self._registry.keys()

    def get_class(self, key: str) -> Type[Any]:
        if key not in self._registry:
            raise KeyError(f"Key '{key}' not found in registry. Available: {list(self._registry.keys())}")
        return self._registry[key]

    def get(self, key: str, *args: Any, **kwargs: Any) -> Any:
        return self.get_class(key)(*args, **kwargs)

    def __contains__(self, key: str) -> bool:
        return key in self._registry

    def __getitem__(self, key: str) -> Any:
        return self.get(key)

ClassRegistry = _ExternalClassRegistry if _ExternalClassRegistry is not None else FallbackClassRegistry
