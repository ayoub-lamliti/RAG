from functools import wraps
from typing import Callable
import sys
from pathlib import Path


def error_handler[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    @wraps(func)
    def wrapper(*args: P.args, **kargs: P.kwargs) -> R:
        try:
            return func(*args, **kargs)
        except Exception as e:
            print(f"Error: location -> {func.__name__} =>", e, file=sys.stderr)
            sys.exit(1)

    return wrapper

@error_handler
def read_file(path: Path):
    return path.read_text(encoding="utf-8", newline="")

