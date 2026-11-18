from pathlib import Path
from pprint import pp
from typing import Any, Callable
from functools import wraps
import sys
from pydantic import BaseModel


class data(BaseModel):
    start: int
    end: int
    content: str


def _error_handler(func: Callable[..., Any]) -> Any:
    @wraps(func)
    def warpper(*args: Any, **kargs: Any) -> Any:
        try:
            return func(*args, **kargs)
        except Exception as e:
            print("Error: ", e, file=sys.stderr)
            sys.exit(1)
    return warpper


@_error_handler
def split_text(content: str, seps: list[str], chunk_size: int) -> list[str]:
    if not content:
        return []
    if len(content) <= chunk_size:
        return [content]
    if not seps or seps[0] == "":
        return ([content[:chunk_size]] +
                split_text(content[chunk_size:], seps, chunk_size))

    _pieces: list[str] = []
    pieces = content.split(seps[0])
    pieces = [piece + seps[0] for piece in pieces[:-1]] + [pieces[-1]]
    for piece in pieces:
        if not piece:
            continue
        if len(piece) <= chunk_size:
            _pieces.append(piece)
        else:
            _pieces.extend(split_text(piece, seps[1:], chunk_size))
    return _pieces


@_error_handler
def chunking(
    content: str, seps: list[str] = ["\n\n", "\n", " ", ""], chunk_size: int = 200, overlap: int = 20
) -> list[data]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size")
    pieces = split_text(content, seps, chunk_size)
    chunks: list[data] = []
    window: list[str] = []
    curr_len = 0
    start_index = 0
    for piece in pieces:
        if curr_len + len(piece) <= chunk_size:
            window.append(piece)
            curr_len += len(piece)
        else:
            if window:
                text = "".join(window)
                end = start_index + curr_len
                chunks.append(data(start=start_index, end=end, content=text))
            while window and (curr_len > overlap or len(piece) + curr_len > chunk_size):
                r = window.pop(0)
                curr_len -= len(r)
                start_index += len(r)
            window.append(piece)
            curr_len += len(piece)
    if window:
        text = "".join(window)
        end = start_index + curr_len
        chunks.append(data(start=start_index, end=end, content=text))
    return chunks


file = Path("./src/rag/bm25.py")
content = file.read_text(encoding="utf-8")

seps_python = ["\nclass", "\ndef", "\n\tdef", "\n\n", "\n", " ", ""]
seps_text = ["\n\n", "\n", " ", ""]


type_text: list[data] = chunking(
    content, overlap=60, seps=seps_python, chunk_size=60)
print("OK", sum(1 for t in type_text if t.content == content[t.start:t.end]))
print("KO", sum(1 for t in type_text if not t.content ==
      content[t.start:t.end]))
print(len(type_text))
