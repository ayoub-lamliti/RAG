"""Shared file, validation, tokenization, and error-handling utilities."""

from functools import wraps
import re
from typing import Callable
import sys
from pathlib import Path
from pydantic import BaseModel, ValidationError
from .constants import RED, RESET
from inflection import underscore


def error_handler[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    """Decorate a callable to report exceptions and exit with an error."""

    @wraps(func)
    def wrapper(*args: P.args, **kargs: P.kwargs) -> R:
        """Execute the decorated callable
        and translate exceptions to errors."""
        try:
            return func(*args, **kargs)
        except ValidationError as e:
            err = e.errors()[0]
            print(
                f"{RED}Error{RESET}: {func.__name__} => "
                f"{err['msg']} (got {err['input']!r})",
                file=sys.stderr,
            )
            sys.exit(1)
        except Exception as e:
            print(
                f"{RED}ERROR{RESET}: {func.__name__}(Function/Method), "
                f"{func.__qualname__.split('.')[0]}(Function/Class):\n\t=>",
                e,
                file=sys.stderr,
            )
            sys.exit(1)

    return wrapper


@error_handler
def read_file(path: Path) -> str:
    """Read a text file while preserving embedded line endings."""
    return path.read_text(encoding="utf-8", newline="")


@error_handler
def load_model[T: BaseModel](path: str, model: type[T]) -> T:
    """Load and validate a Pydantic model from a JSON file."""
    _path = Path(path)
    if not _path.is_file():
        raise ValueError(f"File not found: {path}")
    try:
        return model.model_validate_json(_path.read_text(encoding="utf-8"))
    except ValidationError as e:
        err = e.errors()[0]
        raise ValueError(
            f"Failed to validate model from file: {path}. "
            f"Error at {err['loc']}: {err['msg']}"
        ) from e


@error_handler
def tokenize(text: str) -> list[str]:
    """Normalize text and return its lowercase alphanumeric tokens."""
    _words: list[str] = re.findall(r"\w{2,}+", text)
    result: list[str] = []
    for word in _words:
        res = [w for w in underscore(word).split("_") if len(w) > 1]
        if len(res) > 1:
            result.extend(res)
        result.append(word.lower())
    return result
