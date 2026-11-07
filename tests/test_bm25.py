from pathlib import Path

import bm25s
import pytest

from rag.bm25 import BM25Index

TEXTS = ["lora adapter config", "config server config", "lora server"]


def tok(x):
    return bm25s.tokenize(x, show_progress=False)


@pytest.fixture
def index() -> BM25Index:
    idx = BM25Index()
    idx.build(tok(TEXTS))
    return idx


def test_num_docs(index: BM25Index) -> None:
    assert index._num_docs == 3


def test_build_empty() -> None:
    with pytest.raises(ValueError):
        BM25Index().build(tok([]))


def test_before_build() -> None:
    with pytest.raises(RuntimeError):
        BM25Index().search(tok("lora"), 1)


def test_ranking(index: BM25Index) -> None:
    assert index.search(tok("lora config"), 3)[0][0] == 0


def test_types(index: BM25Index) -> None:
    r = index.search(tok("lora config"), 3)
    assert all(type(d) is int and type(s) is float for d, s in r)


def test_k_zero_and_empty(index: BM25Index) -> None:
    assert index.search(tok("lora"), 0) == []
    assert index.search(tok(""), 5) == []


def test_stopwords_only(index: BM25Index) -> None:
    assert index.search(tok("the is of"), 5) == []


def test_k_clamped(index: BM25Index) -> None:
    assert len(index.search(tok("lora config"), 100)) <= 3


def test_unknown_word(index: BM25Index) -> None:
    assert index.search(tok("blorp"), 2) == []


def test_roundtrip(index: BM25Index, tmp_path: Path) -> None:
    index.save(tmp_path / "i")
    loaded = BM25Index.load(tmp_path / "i")
    assert loaded._num_docs == 3 and loaded.k1 == index.k1
    a = index.search(tok("lora config"), 3)
    b = loaded.search(tok("lora config"), 3)
    assert [d for d, _ in a] == [d for d, _ in b]


def test_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        BM25Index.load(tmp_path / "nope")