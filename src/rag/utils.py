from functools import wraps
from typing import Callable
import sys


def _error_handler[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    @wraps(func)
    def wrapper(*args: P.args, **kargs: P.kwargs) -> R:
        try:
            return func(*args, **kargs)
        except Exception as e:
            print("Error: ", e, file=sys.stderr)
            sys.exit(1)
    return wrapper
