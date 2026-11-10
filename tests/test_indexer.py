from pathlib import Path

import pytest

from rag.bm25 import BM25Index
from rag.chunker import TextChunker
from rag.indexer import Indexer
from rag.scanner import CorpusScanner
from rag.tokenizer import CodeTokenizer

ROOT = Path("data/raw/vllm-0.10.1")
INDEX_DIR = Path("data/processed")


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Small corpus under the relative path the Chunk model requires."""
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
    (ROOT / "c.py").write_text("", encoding="utf-8")
    (ROOT / "f.py").write_bytes(b"def crlf():\r\n    return 1\r\n\r\n" * 40)
    (ROOT / "d.md").write_bytes(b"hello \xff\xfe broken bytes")
    return tmp_path


def make_indexer(root: Path = ROOT) -> Indexer:
    return Indexer(
        CorpusScanner(root),
        TextChunker(200),
        CodeTokenizer(),
        BM25Index(),
        INDEX_DIR,
    )


def test_build_writes_a_consistent_index(corpus: Path) -> None:
    count = make_indexer().build()
    chunks = Indexer.load_chunks(INDEX_DIR)
    bm25 = BM25Index.load(INDEX_DIR / "bm25")
    assert len(chunks) == count == bm25._num_docs > 0


def test_saved_offsets_match_the_files(corpus: Path) -> None:
    make_indexer().build()
    for chunk in Indexer.load_chunks(INDEX_DIR):
        with open(chunk.file_path, encoding="utf-8", newline="") as file:
            assert file.read()[chunk.start : chunk.end] == chunk.text


def test_doc_id_points_to_the_right_chunk(corpus: Path) -> None:
    make_indexer().build()
    chunks = Indexer.load_chunks(INDEX_DIR)
    bm25 = BM25Index.load(INDEX_DIR / "bm25")
    tokenizer = CodeTokenizer()
    for word, name in (("zebracorn", "a.py"), ("quokkaphrase", "b.md")):
        doc_id, _ = bm25.search(tokenizer.tokenize(word), 1)[0]
        assert word in chunks[doc_id].text
        assert chunks[doc_id].file_path.endswith(name)


def test_bad_and_empty_files_are_skipped(corpus: Path) -> None:
    make_indexer().build()
    paths = {c.file_path for c in Indexer.load_chunks(INDEX_DIR)}
    assert not any(p.endswith(("d.md", "c.py")) for p in paths)
    assert any(p.endswith("a.py") for p in paths)


def test_no_whitespace_only_chunk(corpus: Path) -> None:
    (ROOT / "e.py").write_text("x = 1\n" + "\n" * 900 + "y = 2\n")
    make_indexer().build()
    assert all(c.text.strip() for c in Indexer.load_chunks(INDEX_DIR))


def test_two_builds_are_identical(corpus: Path) -> None:
    make_indexer().build()
    first = (INDEX_DIR / "chunks.jsonl").read_bytes()
    make_indexer().build()
    assert (INDEX_DIR / "chunks.jsonl").read_bytes() == first


def test_rebuild_replaces_the_old_index(corpus: Path) -> None:
    make_indexer().build()
    (ROOT / "a.py").write_text("def other():\n    return 'platypusword'\n")
    make_indexer().build()
    bm25 = BM25Index.load(INDEX_DIR / "bm25")
    tokenizer = CodeTokenizer()
    assert bm25.search(tokenizer.tokenize("platypusword"), 1)
    assert not bm25.search(tokenizer.tokenize("zebracorn"), 1)


def test_wrong_root_explains_why(corpus: Path) -> None:
    Path("other").mkdir()
    Path("other/x.py").write_text("print('hello world')\n" * 20)
    with pytest.raises(RuntimeError, match="must start with"):
        make_indexer(Path("other")).build()


def test_empty_corpus_raises(corpus: Path) -> None:
    for path in ROOT.rglob("*"):
        if path.is_file():
            path.unlink()
    (ROOT / "empty.py").write_text("")
    with pytest.raises(RuntimeError, match="No chunk produced"):
        make_indexer().build()


def test_load_chunks_errors(corpus: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Indexer.load_chunks(Path("nowhere"))
    make_indexer().build()
    path = INDEX_DIR / "chunks.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    lines.insert(2, "{not json")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=":3:"):
        Indexer.load_chunks(INDEX_DIR)
