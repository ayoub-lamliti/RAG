from typing import Any, TypeVar
from pydantic import BaseModel


ModelT = TypeVar("ModelT", bound=BaseModel)

def _check_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")

    if value > minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value




class Cli:
    def __init__(self):
        pass
