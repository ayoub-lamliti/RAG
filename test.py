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

from tqdm import tqdm
from time import sleep
from rag.scanner import Scanner
from rag.utils import error_handler, read_file
from rag.tokenizer import CodeTokenizer
from fire import Fire

SUFFIX_DEFAULT = {
    ".py": FileKind.PYTHON,
    ".md": FileKind.MARKDOWN,
    ".txt": FileKind.MARKDOWN,
}

to_save: Path = Path(DEFAULT_INDEX_DIR)
threshold: float = 0.05
regex = r"[a-z0-9]+"

# print(Path(DEFAULT_INDEX_DIR).exists())


# for i in tqdm(range(5)):
#     sleep(2)

#     print(f"Error {i}")

# path = Path("dd/da/dc/file.json")
# p = path.with_name(path.name + ".tmp")
# p.parent.mkdir(parents=True, exist_ok=True)
# with open(p, "w") as f:
#     f.write("hellod")
# p.rename(path)
# exit()


# done


# *? start class chunker---------------------------------------------------------------------
class Chunker:
    def __init__(self, chunk_size: int = 2000):
        self.chunk_size: int = chunk_size
        self.chunks: list[Chunk] = []

        self._splatter: dict[FileKind, Callable[[str, str], list[Chunk]]] = {
            FileKind.MARKDOWN: self.markdownTextSplitter,
            FileKind.PYTHON: self.pythonCodeTextSplitter,
        }

    def chunk(self, content: str, path: str, kind: FileKind) -> list[Chunk]:
        splatter = self._splatter.get(kind)
        self.chunks = []
        if not splatter:
            raise ValueError(f"Unsupported file kind: {kind}")
        result: list[Chunk] = splatter(content, path)
        for doc in result:
            if doc.start < 0 or content[doc.start : doc.end] != doc.text:
                print(content[doc.start : doc.end])
                print("#" * 100)
                print(doc.text)
                raise ValueError(f"Offset mismatch in {path} at index {doc.start}")
            if len(doc.text) > self.chunk_size:
                raise ValueError(f"Oversized chunk in {path}: {len(doc.text)} chars")
        return result

    @error_handler
    def text_splatter(self, content: str, seps: list[str]) -> list[str]:
        if len(content) < self.chunk_size:
            return [content]
        if not seps or seps[0] == "":
            return [content[: self.chunk_size]] + self.text_splatter(
                content[: self.chunk_size], seps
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
            if len(piece) <= self.chunk_size:
                _pieces.append(piece)
            else:
                _pieces.extend(self.text_splatter(piece, seps[1:]))
        return _pieces

    @error_handler
    def chunking(self, content: str, path: str, seps: list[str], kind: FileKind):
        pieces = self.text_splatter(content, seps)
        window: list[str] = []

        start_index: int = 0
        curr_len: int = 0
        overlap: int = self.chunk_size // 20
        for piece in pieces:
            if not piece:
                continue
            if len(piece) + curr_len <= self.chunk_size:
                window.append(piece)
                curr_len += len(piece)
            else:
                text = "".join(window)
                end = start_index + curr_len
                if content[start_index:end] == text:
                    self.chunks.append(
                        Chunk(
                            text=text,
                            file_path=path,
                            start=start_index,
                            end=end,
                            kind=kind,
                        )
                    )
                else:
                    raise ValueError(
                        f"Chunk text does not match original content: {content[start_index:end]} != {text}"
                    )
                while window and (
                    curr_len > overlap or len(piece) + curr_len > self.chunk_size
                ):
                    r = window.pop(0)
                    curr_len -= len(r)
                    start_index += len(r)
                window.append(piece)
                curr_len += len(piece)
        if window:
            text = "".join(window)
            end = start_index + curr_len
            if content[start_index:end] == text:
                self.chunks.append(
                    Chunk(
                        text=text, file_path=path, start=start_index, end=end, kind=kind
                    )
                )
            else:
                raise ValueError(
                    f"Chunk text does not match original content: {content[start_index:end]} != {text}"
                )

    @error_handler
    def markdownTextSplitter(self, content: str, path: str) -> list[Chunk]:
        sepirators = ["\n\n", "\n", " ", ""]
        self.chunking(
            content,
            path,
            sepirators,
            FileKind.MARKDOWN,
        )
        return self.chunks

    @error_handler
    def pythonCodeTextSplitter(self, content: str, path: str) -> list[Chunk]:
        sepirators = ["\nclass", "\ndef", "\n\tdef", "\n\n", "\n", " ", ""]
        self.chunking(
            content,
            path,
            sepirators,
            FileKind.PYTHON,
        )
        return self.chunks

    @error_handler
    def save(self, directory: str):
        path = Path(directory)
        temp = path.with_name(path.name + ".tmp")
        if not temp.exists():
            temp.mkdir(parents=True, exist_ok=True)
        with open(temp, "w", encoding="utf-8") as file:
            file.write("\n".join([chunk.model_dump_json() for chunk in self.chunks]))
        temp.rename(path)

    @error_handler
    def load(self, directory: str) -> list[Chunk]:
        path = Path(directory)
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


# *? end class chunker---------------------------------------------------------------------


# *? start class bm25---------------------------------------------------------------------
class Bm25:
    def __init__(self, chunks: list[Chunk], index: dict[str, dict[int, int]]) -> None:
        self.b = 0.75
        self.k1 = 1.5
        self.chunks: list[tuple[list[str], int]] = [
            (tokenizer.tokenize(c.text), len(c.text)) for c in chunks
        ]
        self.index: dict[str, dict[int, int]] = index
        self.avg = sum(l for _, l in self.chunks) / len(chunks)
        self.total = len(chunks)

    @error_handler
    def tf(
        self,
        q: str,
        length_chunk: int,
        index_chunk: int,
    ):

        frequency: int = self.index.get(q, {}).get(index_chunk, 0)
        normalization = (1 - self.b) + self.b * (length_chunk / self.avg)
        return (frequency * (self.k1 + 1)) / (frequency + self.k1 * normalization)

    @error_handler
    def idf(
        self,
        q: str,
    ):
        n = len(self.index.get(q, {}))
        return log(1 + ((self.total - n + 0.5) / (n + 0.5)))

    @error_handler
    def bm25(
        self,
        query_tokens: list[str],
    ) -> dict[int, float]:
        buffer: dict[int, float] = {}
        for q in query_tokens:
            for i, (_, l) in enumerate(self.chunks):
                if buffer.get(i) is None:
                    buffer[i] = 0
                buffer[i] += self.tf(q, l, i) * self.idf(q)
        return buffer


# *? end class bm25---------------------------------------------------------------------


# *? start class indexer-------------------------------------------------------------------
class Indexer:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks: list[Chunk] = chunks
        self.index: dict[str, dict[int, int]] = {}

    @error_handler
    def indexing(self):
        if self.chunks is None:
            raise ValueError("Chunks are not loaded")
        for i, chunk in enumerate(self.chunks):
            words = tokenizer.tokenize(chunk.text)
            for word in words:
                if self.index.get(word) is None:
                    self.index[word] = {}
                self.index[word][i] = self.index[word].get(i, 0) + 1

    @error_handler
    def load(self, directory: str):
        self.index = {}
        with open(directory, encoding="utf-8") as file:
            for line in file:
                for k, v in json.loads(line).items():
                    self.index[k] = {int(i): int(n) for i, n in v.items()}

    @error_handler
    def save(self, directory: str):
        if self.index is None:
            raise ValueError("Index is not built")
        path = Path(directory)
        temp = path.with_name(path.name + ".tmp")
        if not temp.exists():
            temp.mkdir(parents=True, exist_ok=True)
        with open(temp, "w", encoding="utf-8") as file:
            file.write("\n".join([json.dumps({w: l}) for w, l in self.index.items()]))
        temp.rename(path)


# *? end class indexer---------------------------------------------------------------------


# *? start class evaluator-------------------------------------------------------------------


class Evaluator:
    def __init__(self, bm25: Bm25) -> None:
        self._bm25: Bm25 = bm25

    @staticmethod
    def iou(first: MinimalSource, second: MinimalSource):
        intresection = min(
            first.last_character_index, second.last_character_index
        ) - max(first.first_character_index, second.first_character_index)
        if intresection <= 0:
            return 0.0
        union = max(first.last_character_index, second.last_character_index) - min(
            first.first_character_index, second.first_character_index
        )

        return intresection / union

    @error_handler
    def is_hit(
        self,
        found: MinimalSource,
        correct: MinimalSource,
    ):
        return (
            found.file_path == correct.file_path
            and self.iou(found, correct) >= threshold
        )

    @error_handler
    def question_recall(
        self, result: list[MinimalSource], correct: list[MinimalSource], k: int
    ) -> float:
        return sum(
            1 for c in correct if any(self.is_hit(c, r) for r in result[:k])
        ) / len(correct)

    @error_handler
    def retrieve(
        self,
        query_tokens: list[str],
        chunks: list[Chunk],
        k: int = 10,
    ) -> list[MinimalSource]:
        buffer = self._bm25.bm25(query_tokens)
        k = min(len(buffer), k)
        result = sorted(buffer.items(), key=lambda item: -item[1])[:k]
        return [
            MinimalSource(
                file_path=chunks[id].file_path,
                first_character_index=chunks[id].start,
                last_character_index=chunks[id].end,
            )
            for id, _ in result
        ]

    def recall_at_k(
        self, correction: dict[str, list[MinimalSource]]
    ) -> dict[int, float]:
        ks: dict[int, float] = {k: 0 for k in [1, 3, 5, 10]}
        for q, ls in correction.items():
            query_tokens = tokenizer.tokenize(q)
            for k in ks:
                result = self.retrieve(query_tokens, chunks)
                ks[k] += self.question_recall(result, ls, k)
        return {k: s / len(correction) for k, s in ks.items()}

    def ev(self, path):
        correction: dict[str, list[MinimalSource]] = {}
        with open(path) as file:
            for l in RagDataset.model_validate_json(file.read()).rag_questions:
                if isinstance(l, AnsweredQuestion):
                    correction[l.question] = l.sources

        for k, v in self.recall_at_k(correction).items():
            print(f"k@{k}: {v:.3f} {v:.1%}%")


# *? end class retrever---------------------------------------------------------------------


#! start init instance here
scanner = Scanner(CORPUS_PREFIX)
tokenizer = CodeTokenizer()
_chunker = Chunker()
chunks = _chunker.load(f"{DEFAULT_INDEX_DIR}/{CHUNKS_FILENAME}")
indexer = Indexer(chunks)
indexer.indexing()
bm25 = Bm25(chunks, indexer.index)
evaluator = Evaluator(bm25)
#! end init instance here


# *? start class Cli-------------------------------------------------------------------


class Cli:
    def __init__(self, evaluator: Evaluator, chunks: list[Chunk]) -> None:
        self.evaluator: Evaluator = evaluator
        self.chunks = chunks

    @error_handler
    def search(self, query: str, k: int = 10):
        if k <= 0:
            raise ValueError("k must be a positive integer")
        if not query:
            raise ValueError("query must be a non-empty string")
        query_tokens = tokenizer.tokenize(query)
        result: list[MinimalSource] = self.evaluator.retrieve(
            query_tokens, self.chunks, k
        )
        return "\n".join(
            [
                f"{r.file_path} [{r.first_character_index}:{r.last_character_index}]"
                for r in result
            ]
        )


# *? end class Cli---------------------------------------------------------------------


# done
@error_handler
def build():
    founds: dict[FileKind, list[Path]] = scanner.scan()
    chunks: list[Chunk] = []
    for kind, paths in founds.items():
        for path in paths:
            chunks.extend(
                _chunker.chunk(
                    read_file(path),
                    path.as_posix(),
                    kind,
                )
            )
    if to_save.exists():
        shutil.rmtree(DEFAULT_INDEX_DIR)
    to_save.mkdir(parents=True)
    with open(to_save / CHUNKS_FILENAME, "w", encoding="utf-8") as file:
        file.write("\n".join([chunk.model_dump_json() for chunk in chunks]))

    with open(to_save / INDEX_FILENAME, "w", encoding="utf-8") as file:
        file.write("\n".join([json.dumps({w: l}) for w, l in indexer.index.items()]))


start = time.perf_counter()
build()
print(f"{time.perf_counter() - start:.4f}s")


if __name__ == "__main__":

    Fire(Cli(evaluator, chunks))
    exit()
    paths = {
        "code": "data/datasets_public/public/AnsweredQuestions/dataset_code_public.json",
        "docs": "data/datasets_public/public/AnsweredQuestions/dataset_docs_public.json",
    }

    for name, path in paths.items():
        print("\t", "#" * 9)
        print("\t", "#", name.upper(), "#")
        print("\t", "#" * 7)
        start = time.perf_counter()
        evaluator.ev(path)
        print(f"{time.perf_counter() - start:.4f}s")
