from pathlib import Path
from pprint import pp
from typing import Callable
from functools import wraps
import sys
import json
from rag.model import (
    Chunk,
    FileKind,
    RagDataset,
    MinimalSource,
    AnsweredQuestion,
    UnansweredQuestion,
)
from rag.constants import (
    CHUNKS_FILENAME,
    CORPUS_PREFIX,
    DEFAULT_INDEX_DIR,
    BM25_DIRNAME,
    INDEX_FILENAME,
)
import shutil
from bm25s import BM25
import re
from math import log
import time

SUFFIX_DEFAULT = {
    ".py": FileKind.PYTHON,
    ".md": FileKind.MARKDOWN,
    ".txt": FileKind.MARKDOWN,
}
to_save: Path = Path(DEFAULT_INDEX_DIR)
threshold: float = 0.05
regex = r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\W|$)|\d+"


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


@error_handler
def indexing() -> dict[str, dict[int, int]]:
    chunks = load_chunks()
    index: dict = dict()

    for i, chunk in enumerate(chunks):
        words = tokenize(chunk.text.lower())
        for word in words:
            if index.get(word) is None:
                index[word] = {}
            index[word][i] = index[word].get(i, 0) + 1
    return index


@error_handler
def scanner(root: str):
    root_path = Path(root)
    if not root_path.is_dir():
        raise ValueError(f"Corpus root not found: {root_path}")
    found: dict[FileKind, list[Path]] = {kind: [] for kind in FileKind}
    for file in sorted(root_path.rglob("*")):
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
        return [content[:chunk_size]] + text_splatter(
            content[:chunk_size], seps, chunk_size
        )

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
            if content[start_index:end] == text:
                chunks.append(
                    Chunk(
                        text=text, file_path=path, start=start_index, end=end, kind=kind
                    )
                )
            else:
                raise ValueError(
                    f"Chunk text does not match original content: {content[start_index:end]} != {text}"
                )
            while window and (curr_len > overlap or len(piece) + curr_len > chunk_size):
                r = window.pop(0)
                curr_len -= len(r)
                start_index += len(r)
            window.append(piece)
            curr_len += len(piece)
    if window:
        text = "".join(window)
        end = start_index + curr_len
        if content[start_index:end] == text:
            chunks.append(
                Chunk(text=text, file_path=path, start=start_index, end=end, kind=kind)
            )
        else:
            raise ValueError(
                f"Chunk text does not match original content: {content[start_index:end]} != {text}"
            )
    return chunks


@error_handler
def tokenize(s: str) -> list[str]:
    return re.findall(regex, s)


@error_handler
def build():
    founds: dict[FileKind, list[Path]] = scanner(CORPUS_PREFIX)
    chunks: list[Chunk] = []
    for kind, paths in founds.items():
        for path in paths:
            chunks.extend(
                chunking(
                    read_file(path),
                    path.as_posix(),
                    ["\n\n", "\n", " ", ""],
                    2000,
                    kind,
                )
            )
    if to_save.exists():
        shutil.rmtree(DEFAULT_INDEX_DIR)
    to_save.mkdir(parents=True)
    with open(to_save / CHUNKS_FILENAME, "w", encoding="utf-8") as file:
        file.write("\n".join([chunk.model_dump_json() for chunk in chunks]))

    with open(to_save / INDEX_FILENAME, "w", encoding="utf-8") as file:
        file.write("\n".join([json.dumps({w: l}) for w, l in indexing().items()]))


@error_handler
def load() -> tuple[BM25, int]:
    save_to = Path(to_save / BM25_DIRNAME)
    if not (save_to / "params.index.json").is_file():
        raise ValueError(f"BM25 index not found: {save_to}")
    instance = BM25()
    loaded_retriever = instance.load(save_to)
    return (loaded_retriever, loaded_retriever.scores["num_docs"])


@error_handler
def load_chunks():
    path = Path(to_save / CHUNKS_FILENAME)
    if not path.is_file():
        raise ValueError(f"Chunks file not found: {path}")
    chunks: list[Chunk] = []
    with open(path, encoding="utf-8", newline="") as file:
        for i, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                chunks.append(Chunk.model_validate_json(line))
            except Exception as e:
                raise ValueError(f"Failed to parse chunk at line {i}: {e}")
    return chunks


@error_handler
def search(query: str, chunks: list[Chunk], k: int = 10):
    build()
    loaded_retriever, num_docs = load()
    chunks = load_chunks()
    if num_docs != len(chunks):
        raise ValueError(
            f"Number of documents in BM25 index ({num_docs}) does not match number of chunks ({len(chunks)})"
        )
    query_tokens = tokenize(query)
    result = loaded_retriever.retrieve([query_tokens], k=k)
    return result, chunks


def tf(
    q: str, index: dict[str, dict[int, int]], chunk: str, avg: float, index_chunk: int
):
    b = 0.75
    k = 1.6

    frequency: int = index.get(q, {}).get(index_chunk, 0)
    normalization = (1 - b) + b * (len(chunk) / avg)
    return (frequency * (k + 1)) / (frequency + k * normalization)


def idf(
    q: str,
    index: dict[str, dict[int, int]],
    total: int,
):
    n = len(index.get(q, {}))
    return log(1 + ((total - n + 0.5) / (n + 0.5)))


def bm25(
    q: str,
    index: dict[str, dict[int, int]],
    avg: float,
    total: int,
    chunks: list[Chunk],
    buffer: dict[int, float],
):

    for i, c in enumerate(chunks):
        if buffer.get(i) is None:
            buffer[i] = 0
        buffer[i] += tf(q, index, c.text, avg, i) * idf(q, index, total)


def load_indx() -> dict[str, dict[int, int]]:
    index: dict[str, dict[int, int]] = dict()
    with open(to_save / INDEX_FILENAME, encoding="utf-8") as file:
        for line in file:
            for k, v in json.loads(line).items():
                index[k] = {int(i): int(n) for i, n in v.items()}
    return index


def iou(first: MinimalSource, second: MinimalSource):
    intresection = min(first.last_character_index, second.last_character_index) - max(
        first.first_character_index, second.first_character_index
    )
    if intresection <= 0:
        return 0.0
    union = max(first.last_character_index, second.last_character_index) - min(
        first.first_character_index, second.first_character_index
    )

    return intresection / union


def is_hit(
    found: MinimalSource,
    correct: MinimalSource,
):
    return found.file_path == correct.file_path and iou(found, correct) >= threshold


def retrieve(
    query_tokens: list[str],
    chunks: list[Chunk],
    index: dict[str, dict[int, int]],
    k: int = 10,
) -> list[MinimalSource]:
    buffer: dict[int, float] = {}
    avg = sum(len(c.text) for c in chunks) / len(chunks)
    for q in query_tokens:
        bm25(q, index, avg, len(chunks), chunks, buffer)
    result = sorted(buffer.items(), key=lambda item: -item[1])[:k]
    return [
        MinimalSource(
            file_path=chunks[id].file_path,
            first_character_index=chunks[id].start,
            last_character_index=chunks[id].end,
        )
        for id, _ in result
    ]


def question_recall(
    result: list[MinimalSource], correct: list[MinimalSource], k: int
) -> float:
    return sum(1 for c in correct if any(is_hit(c, r) for r in result[:k])) / len(
        correct
    )


def recall_at_k(correction: dict[str, list[MinimalSource]]) -> dict[int, float]:
    ks: dict[int, float] = {k: 0 for k in [1, 3, 5, 10]}
    for q, ls in correction.items():
        query_tokens = tokenize(q.lower())
        for k in ks:
            result = retrieve(query_tokens, chunks, index)
            ks[k] += question_recall(result, ls, k)
    return {k: s / len(correction) for k, s in ks.items()}


def ev(path):
    correction: dict[str, list[MinimalSource]] = {}
    with open(path) as file:
        for l in RagDataset.model_validate_json(file.read()).rag_questions:
            if isinstance(l, AnsweredQuestion):
                correction[l.question] = l.sources

    for k, v in recall_at_k(correction).items():
        print(f"k@{k}: {v:.3f} {v:.1%}%")

start = time.perf_counter()
build()
print(f"{time.perf_counter() - start:.4f}s")
exit()
chunks = load_chunks()
index = load_indx()

paths = {
    "code": "data/datasets_public/public/AnsweredQuestions/dataset_code_public.json",
    "docs": "data/datasets_public/public/AnsweredQuestions/dataset_docs_public.json",
}

for name, path in paths.items():
    print("\t", "#"*9)
    print("\t", "#", name.upper(), "#")
    print("\t", "#"*7)
    start = time.perf_counter()
    ev(path)
    print(f"{time.perf_counter() - start:.4f}s")
