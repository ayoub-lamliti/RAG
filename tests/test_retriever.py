from pathlib import Path

import pytest

from rag.bm25 import BM25Index
from rag.chunker import TextChunker
from rag.indexer import Indexer
from rag.retriever import Retriever
from rag.scanner import CorpusScanner
from rag.tokenizer import CodeTokenizer

ROOT = Path("data/raw/vllm-0.10.1")
INDEX_DIR = Path("data/processed")


@pytest.fixture
def retriever(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Retriever:
    """Retriever over a small corpus indexed under a relative path."""
    monkeypatch.chdir(tmp_path)
    (ROOT / "sub").mkdir(parents=True)
    functions = "\n\n".join(
        f"def function_{i}(value):\n    return value + {i}  # note {i}"
        for i in range(30)
    )
    functions += "\n\ndef special():\n    return 'zebracorn'\n"
    (ROOT / "a.py").write_text(functions, encoding="utf-8", newline="")
    (ROOT / "sub" / "b.md").write_text(
        "# Title\n\nSome words here.\n\n## Other\n\nquokkaphrase is here.\n" * 10,
        encoding="utf-8",
        newline="",
    )
    tokenizer = CodeTokenizer()
    Indexer(
        CorpusScanner(ROOT),
        TextChunker(200),
        tokenizer,
        BM25Index(),
        INDEX_DIR,
    ).build()
    return Retriever(INDEX_DIR, tokenizer)


def test_sources_cover_the_searched_word(retriever: Retriever) -> None:
    for word, name in (("zebracorn", "a.py"), ("quokkaphrase", "b.md")):
        source = retriever.search(word, 1)[0]
        assert source.file_path.endswith(name)
        with open(source.file_path, encoding="utf-8", newline="") as file:
            text = file.read()
        first, last = source.first_character_index, source.last_character_index
        assert word in text[first:last]


def test_source_is_exactly_its_chunk(retriever: Retriever) -> None:
    query = "function value note"
    chunks = retriever.retrieve(query, 10)
    sources = retriever.search(query, 10)
    assert chunks and len(chunks) == len(sources)
    for chunk, source in zip(chunks, sources):
        with open(source.file_path, encoding="utf-8", newline="") as file:
            text = file.read()
        first, last = source.first_character_index, source.last_character_index
        assert text[first:last] == chunk.text


def test_k_limits_the_results(retriever: Retriever) -> None:
    assert len(retriever.search("function value", 3)) <= 3
    assert retriever.search("function value", 0) == []
    assert retriever.search("function value", -2) == []


@pytest.mark.parametrize("query", ["", "   ", "???", "the is of"])
def test_degenerate_queries_return_nothing(retriever: Retriever, query: str) -> None:
    assert retriever.search(query, 5) == []


def test_unknown_words_return_nothing(retriever: Retriever) -> None:
    assert retriever.search("qwertyzzz", 5) == []


def test_sources_are_never_too_long(retriever: Retriever) -> None:
    for source in retriever.search("function value note", 10):
        width = source.last_character_index - source.first_character_index
        assert 0 < width <= 200


def test_same_query_same_answer(retriever: Retriever) -> None:
    assert retriever.search("function value", 5) == retriever.search(
        "function value", 5
    )


def test_missing_index(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Retriever(tmp_path / "nowhere", CodeTokenizer())


def test_corrupted_index_is_detected(retriever: Retriever) -> None:
    path = INDEX_DIR / "chunks.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Index corrupted"):
        Retriever(INDEX_DIR, CodeTokenizer())
