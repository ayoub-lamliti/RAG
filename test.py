from pathlib import Path
from pprint import pp
from typing import Callable
from functools import wraps
import sys
from rag.model import Chunk, FileKind
from rag.constants import CHUNKS_FILENAME, CORPUS_PREFIX, DEFAULT_INDEX_DIR
import shutil

SUFFIX_DEFAULT = {
    ".py": FileKind.PYTHON,
    ".md": FileKind.MARKDOWN,
    ".txt": FileKind.MARKDOWN
}


def error_handler[**P, R](func: Callable[P, R]) -> Callable[P, R]:
    @wraps(func)
    def wrapper(*args: P.args, **kargs: P.kwargs) -> R:
        try:
            return func(*args, **kargs)
        except Exception as e:
            print("Error: ", e, file=sys.stderr)
            sys.exit(1)
    return wrapper


@error_handler
def read_file(path: Path):
    return path.read_text(encoding="utf-8", newline="")


@error_handler
def scanner(root: str):
    root: Path = Path(root)
    if not root.is_dir():
        ValueError(f"Corpus root not found: {root}")
    found: dict[FileKind, list[Path]] = {kind: [] for kind in FileKind}
    for file in root.rglob("*"):
        if not file.is_file():
            continue
        suffix = SUFFIX_DEFAULT.get(file.suffix.lower())
        if suffix is not None:
            found[suffix].append(file)
    return found


@error_handler
def text_splatter(content: str, seps: list[str], chunk_size: int) -> list[str]:
    if len(content) < chunk_size:
        return [content]
    if not seps or seps[0] == "":
        return [
            content[:chunk_size] +
            text_splatter(content[:chunk_size], seps, chunk_size)
        ]

    pieces = content.split(seps[0])
    if seps[0] in ["\nclass", "\ndef", "\n\ndef"]:
        pieces = [pieces[0]] + [seps[0] + piece for piece in pieces[1:]]
    else:
        pieces = [piece + seps[0] for piece in pieces[:-1]] + [pieces[-1]]
    _pieces: list[str] = []
    for piece in pieces:
        if not piece:
            continue
        if len(piece) <= chunk_size:
            _pieces.append(piece)
        else:
            _pieces.extend(text_splatter(piece, seps[1:], chunk_size))
    return _pieces


@error_handler
def chunking(content: str, path: str, seps: list[str], chunk_size: int, kind: FileKind):
    pieces = text_splatter(content, seps, chunk_size)
    window: list[str] = []
    chunks: list[Chunk] = []

    start_index: int = 0
    curr_len: int = 0
    overlap: int = chunk_size // 20
    for piece in pieces:
        if not piece:
            continue
        if len(piece) + curr_len <= chunk_size:
            window.append(piece)
            curr_len += len(piece)
        else:
            text = "".join(window)
            end = start_index + curr_len
            chunks.append(Chunk(text=text, file_path=path,
                          start=start_index, end=end, kind=kind))
            while window and (curr_len > overlap or len(piece) + curr_len > chunk_size):
                r = window.pop(0)
                curr_len -= len(r)
                start_index += len(r)
            window.append(piece)
            curr_len += len(piece)
    if window:
        text = "".join(window)
        end = start_index + curr_len
        chunks.append(Chunk(text=text, file_path=path,
                            start=start_index, end=end, kind=kind))
    return chunks


def load_model():
    ...


def build():
    founds: dict[FileKind, list[Path]] = scanner(CORPUS_PREFIX)
    chunks: list[Chunk] = []
    for kind, paths in founds.items():
        for path in paths:
            chunks.extend(chunking(
                read_file(path), path.as_posix(), ["\n\n", "\n", " ", ""], 2000, kind))

    file_to_save: Path = Path(DEFAULT_INDEX_DIR + "/" + CHUNKS_FILENAME)
    if file_to_save.exists():
        shutil.rmtree(DEFAULT_INDEX_DIR)
    file_to_save.write_text(chunks)
    
build()