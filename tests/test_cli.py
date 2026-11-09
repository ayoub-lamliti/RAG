import json
from pathlib import Path

import pytest

from rag.cli import RagCLI
from rag.model import StudentSearchResults

ROOT = Path("data/raw/vllm-0.10.1")
PREFIX = "data/raw/vllm-0.10.1/"
DATASET = "dataset_docs_public.json"


def write_dataset(directory: Path, with_answers: bool) -> Path:
    a = (ROOT / "a.py").read_text(encoding="utf-8")
    b = (ROOT / "sub" / "b.md").read_text(encoding="utf-8")
    i, j = a.index("zebracorn"), b.index("quokkaphrase")
    questions = [
        ("q1", "Where is zebracorn?", "a.py", i - 20, i + 30),
        ("q2", "What is quokkaphrase?", "sub/b.md", j - 10, j + 40),
    ]
    items = []
    for qid, text, path, first, last in questions:
        item: dict[str, object] = {"question_id": qid, "question": text}
        if with_answers:
            item["sources"] = [
                {
                    "file_path": PREFIX + path,
                    "first_character_index": first,
                    "last_character_index": last,
                }
            ]
            item["answer"] = "x"
        items.append(item)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / DATASET
    path.write_text(json.dumps({"rag_questions": items}), encoding="utf-8")
    return path


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project folder with a small corpus and its index."""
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
    RagCLI().index(max_chunk_size=200)
    return tmp_path


def test_index_reports_the_chunk_count(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    RagCLI().index(max_chunk_size=200)
    assert "Ingestion complete! Indexed" in capsys.readouterr().out


def test_search_prints_path_and_range(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    RagCLI().search("zebracorn", k=3)
    first_line = capsys.readouterr().out.splitlines()[0]
    assert first_line.startswith(PREFIX + "a.py [")
    assert first_line.endswith("]")


@pytest.mark.parametrize(
    ("query", "k"), [("", 5), (12345, 5), ("???", 5), ("zebracorn", 0)]
)
def test_degenerate_search_prints_nothing(
    project: Path, capsys: pytest.CaptureFixture[str], query: object, k: int
) -> None:
    RagCLI().search(query, k=k)  # type: ignore[arg-type]
    assert capsys.readouterr().out == ""


def test_dataset_search_then_evaluate(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    unanswered = write_dataset(Path("data/datasets_public/public/UnansweredQuestions"), False)
    answered = write_dataset(Path("data/datasets_public/public/AnsweredQuestions"), True)
    save_dir = Path("data/output/search_results/Unanswered")
    RagCLI().search_dataset(str(unanswered), k=5, save_directory=str(save_dir))
    saved = save_dir / DATASET
    results = StudentSearchResults.model_validate_json(
        saved.read_text(encoding="utf-8")
    )
    assert results.k == 5 and len(results.search_results) == 2
    capsys.readouterr()
    RagCLI().evaluate(str(saved), str(answered))
    out = capsys.readouterr().out
    assert "Questions evaluated: 2" in out
    assert "Recall@5: 1.000" in out


def test_k_is_limited_in_the_saved_file(project: Path) -> None:
    unanswered = write_dataset(Path("data/datasets_public/public/UnansweredQuestions"), False)
    RagCLI().search_dataset(str(unanswered), k=1, save_directory="out")
    results = StudentSearchResults.model_validate_json(
        Path("out", DATASET).read_text(encoding="utf-8")
    )
    assert all(len(r.retrieved_sources) <= 1 for r in results.search_results)


def test_errors_are_clean(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    Path("bad.json").write_text("{not json", encoding="utf-8")
    cli = RagCLI()
    calls = [
        lambda: cli.search("zebracorn", k=-1),
        lambda: cli.search("zebracorn", k="abc"),  # type: ignore[arg-type]
        lambda: cli.search("zebracorn", index_dir="nowhere"),
        lambda: cli.search_dataset("nope.json"),
        lambda: cli.search_dataset("bad.json"),
        lambda: cli.evaluate("bad.json", "bad.json"),
        lambda: cli.index(max_chunk_size=0),
        lambda: cli.index(max_chunk_size=5000),
        lambda: cli.index(corpus_dir="nowhere"),
    ]
    for call in calls:
        with pytest.raises(SystemExit) as exc:
            call()
        assert exc.value.code == 1
        assert capsys.readouterr().err.startswith("Error:")
