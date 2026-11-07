import shutil
from pathlib import Path
from tqdm import tqdm

from rag.bm25 import BM25Index
from rag.chunker import TextChunker
from rag.model import Chunk
from rag.tokenizer import CodeTokenizer
from rag.scanner import CorpusScanner
from rag.constants import BM25_DIRNAME, CHUNKS_FILENAME


class Indexer:
    def __init__(
        self,
        scanner: CorpusScanner,
        chunker: TextChunker,
        tokenizer: CodeTokenizer,
        bm25: BM25Index,
        index_dir: Path,
    ) -> None:
        self._scanner = scanner
        self._chunker = chunker
        self._tokenizer = tokenizer
        self._bm25 = bm25
        self._index_dir = index_dir

    @staticmethod
    def _read_file(path: Path) -> str:
        with open(path, encoding="utf-8", newline="") as file:
            return file.read()

    def _chunk_corpus(self) -> tuple[list[Chunk], list[str]]:
        corpus = self._scanner.scan()
        total_files = sum(len(paths) for paths in corpus.values())
        chunks: list[Chunk] = []
        failed_files: list[str] = []

        with tqdm(total=total_files, desc="Chunking") as bar:
            for kind, paths in corpus.items():
                for path in paths:
                    try:
                        content = self._read_file(path)
                        file_chunks = self._chunker.chunk(
                            kind, path.as_posix(), content
                        )
                    except (OSError, UnicodeDecodeError, ValueError) as e:
                        failed_files.append(f"{path}:{e}")
                        continue
                    finally:
                        bar.update(1)
                    chunks.extend(c for c in file_chunks if c.text.strip())
        return chunks, failed_files

    def build(self, incremental: bool = False) -> int:
        chunks, failures = self._chunk_corpus()
        if not chunks:
            reason = failures[0] if failures else "no readable text found"
            raise RuntimeError(
                f"No chunk produced ({len(failures)} files failed). "
                f"First error: {reason}"
            )
        if failures:
            tqdm.write(f"{len(failures)} files skipped, first errors:")
            for message in failures[:5]:
                tqdm.write(f"  {message}")
        tokenized = self._tokenizer.tokenize([c.text for c in chunks])
        if len(tokenized.ids) != len(chunks):
            raise RuntimeError(
                f"Token lists ({len(tokenized.ids)}) and chunks "
                f"({len(chunks)}) are misaligned"
            )
        self._bm25.build(tokenized)
        self._save(chunks)
        return len(chunks)

    def _save(self, chunks: list[Chunk]) -> None:
        tmp_dir = self._index_dir.with_name(self._index_dir.name + ".tmp")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True)
        self._bm25.save(tmp_dir / BM25_DIRNAME)
        with open(
            tmp_dir / CHUNKS_FILENAME, "w", encoding="utf-8", newline="\n"
        ) as file:
            for chunk in chunks:
                file.write(chunk.model_dump_json() + "\n")
        shutil.rmtree(self._index_dir, ignore_errors=True)
        tmp_dir.rename(self._index_dir)

    @staticmethod
    def load_chunks(index_dir: Path) -> list[Chunk]:
        path = index_dir / CHUNKS_FILENAME
        if not path.is_file():
            raise FileNotFoundError(
                f"No index in {index_dir}: run the index command first"
            )
        chunks: list[Chunk] = []
        i = 0
        with open(path, encoding="utf-8") as file:
            for number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    chunks.append(Chunk.model_validate_json(line))
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: invalid chunk: {exc}") from exc
        return chunks
