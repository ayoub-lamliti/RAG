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
    return re.findall(r"\w+", s)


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
    k = 1.5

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


def load_indx():
    index = dict()
    with open(to_save / INDEX_FILENAME, encoding="utf-8") as file:
        for line in file:
            for k, v in json.loads(line).items():
                index[k] = {int(i): int(n) for i, n in v.items()}
    return index


start = time.perf_counter()
build()
chunks = load_chunks()
print(len(chunks))
index = load_indx()
# print(index["spdx"])
# print("total: ", sum(i for i in index["spdx"].values()))
# print("files: ", sum(1 for _ in index["spdx"]))
print(f"{time.perf_counter() - start:.4f}s")

# # exit()
# query = "How do you achieve reproducible results in vLLM?"
# query_tokens = tokenize(query.lower())
# avg = sum(len(c.text) for c in chunks) / len(chunks)
# buffer: dict[int, float] = {}
# for q in query_tokens:
#     bm25(q, index, avg, len(chunks), chunks, buffer)


# for l, s in sorted(buffer.items(), key=lambda x: -x[1])[:10]:
#     print(chunks[l].file_path)


def iou(text_first: MinimalSource, text_second: MinimalSource):
    intresection = min(
        text_first.last_character_index, text_second.last_character_index
    ) - max(text_first.first_character_index, text_second.first_character_index)
    if intresection <= 0:
        return 0.0
    union = max(
        text_first.last_character_index, text_second.last_character_index
    ) - min(text_first.first_character_index, text_second.first_character_index)

    return intresection / union


def is_hit(
    path_first: Path,
    path_second: Path,
    text_first: MinimalSource,
    text_second: MinimalSource,
):
    return path_first == path_second and iou(text_first, text_second) > threshold


def retrieve(query_tokens: list[str], k: int = 10):
    buffer: dict[int, float] = {}
    avg = sum(len(c.text) for c in chunks) / len(chunks)
    for q in query_tokens:
        bm25(q, index, avg, len(chunks), chunks, buffer)
    return sorted(buffer.items(), key=lambda item: -item[1])[:k]


correction: dict[str, list[MinimalSource]] = {}
code = "data/datasets_public/public/AnsweredQuestions/dataset_code_public.json"
docs = "data/datasets_public/public/AnsweredQuestions/dataset_docs_public.json"
with open(code) as file:
    for l in RagDataset.model_validate_json(file.read()).rag_questions:
        if isinstance(l, AnsweredQuestion):
            correction[l.question] = l.sources


ks: dict[int, float] = {k: 0 for k in [1, 3, 5, 10]}


for q, ls in correction.items():
    query_tokens = tokenize(q.lower())
    for k in ks:
        ks[k] += sum(score for _, score in retrieve(query_tokens, k))

for k, v in ks.items():
    print(f"k@{k}: {v/len(correction):.3f}%")
