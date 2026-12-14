from functools import wraps
import re
from typing import Callable
import sys
from pathlib import Path
from pydantic import BaseModel, ValidationError
from rag.constants import RED, RESET


def error_handler[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    @wraps(func)
    def wrapper(*args: P.args, **kargs: P.kwargs) -> R:
        try:
            return func(*args, **kargs)
        except Exception as e:
            print(
                f"{RED}Error{RESET}: {func.__name__}(Function/Method), "
                f"{func.__qualname__.split('.')[0]}(Function/Class):\n\t=>",
                e,
                file=sys.stderr,
            )
            sys.exit(1)

    return wrapper


@error_handler
def read_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", newline="")


@error_handler
def load_model[T: BaseModel](path: str, model: type[T]) -> T:
    _path = Path(path)
    if not _path.is_file():
        raise ValueError(f"File not found: {path}")
    try:
        return model.model_validate_json(_path.read_text(encoding="utf-8"))
    except ValidationError as e:
        raise ValueError(
            f"Failed to validate model from file: {path}. "
            f"Error: {e.errors()[0]['msg']}"
        ) from e


@error_handler
def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())
