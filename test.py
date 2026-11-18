from pathlib import Path
from pprint import pp
from typing import Callable
from functools import wraps
import sys
from rag.model import Chunk, FileKind


def _error_handler[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    @wraps(func)
    def wrapper(*args: P.args, **kargs: P.kwargs) -> R:
        try:
            return func(*args, **kargs)
        except Exception as e:
            print("Error: ", e, file=sys.stderr)
            sys.exit(1)
    return wrapper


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
    if seps[0] in ["\nclass", "\ndef", "\n\tdef"]:
        pieces = [pieces[0]] + [seps[0] + piece for piece in pieces[1:]]
    else:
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
    content: str,
    path: str,
    kind: FileKind,
    seps: list[str],
    chunk_size: int,
) -> list[Chunk]:
    overlap = chunk_size // 20
    pieces = split_text(content, seps, chunk_size)
    chunks: list[Chunk] = []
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
                chunks.append(Chunk(start=start_index, end=end,
                                    text=text, file_path=path, kind=kind))
            while window and (curr_len > overlap or len(piece) + curr_len > chunk_size):
                r = window.pop(0)
                curr_len -= len(r)
                start_index += len(r)
            window.append(piece)
            curr_len += len(piece)
    if window:
        text = "".join(window)
        end = start_index + curr_len
        chunks.append(Chunk(start=start_index, end=end,
                            text=text, file_path=path, kind=kind))
    return chunks


@_error_handler
def markdownTextSplitter(content: str, path: str, chunk_size: int = 2000) -> list[Chunk]:
    sepirators = ["\n\n", "\n", " ", ""]
    return chunking(content,  path, FileKind.MARKDOWN, sepirators, chunk_size)


@_error_handler
def pythonCodeTextSplitter(content: str, path: str, chunk_size: int = 2000) -> list[Chunk]:
    sepirators = ["\nclass", "\ndef", "\n\tdef", "\n\n", "\n", " ", ""]
    return chunking(content,  path, FileKind.PYTHON, sepirators, chunk_size)


# file = Path("data/raw/vllm-0.10.1/CMakeLists.txt")
# content = file.read_text(encoding="utf-8")


# result: list[Chunk] = markdownTextSplitter(content, file.as_posix())

# print("OK", sum(1 for t in result if t.text == content[t.start:t.end]))
# print("KO", sum(1 for t in result if not t.text ==
#       content[t.start:t.end]))
# print(len(result))

# print("#"*100)
# file = Path("data/raw/vllm-0.10.1/setup.py")
# content = file.read_text(encoding="utf-8")
# result: list[Chunk] = pythonCodeTextSplitter(content, file.as_posix())

# print("OK", sum(1 for t in result if t.text == content[t.start:t.end]))
# print("KO", sum(1 for t in result if not t.text ==
#       content[t.start:t.end]))
# print(len(result))