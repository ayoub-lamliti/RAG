from pathlib import Path
import pytest
from rag.cli import Cli
from rag.model import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)


def test_cli_search_dataset_and_evaluate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.chdir(tmp_path)

    # 1. تحضير ملف فـ الكوربوس وفهرسته
    corpus_dir = Path("data/raw/vllm-0.10.1")
    corpus_dir.mkdir(parents=True)
    target_file = corpus_dir / "scheduler.py"
    content = "def schedule_batch_requests():\n    return True\n"
    target_file.write_text(content, encoding="utf-8")

    cli = Cli()
    cli.index(max_chunk_size=500, corpus_dir="data/raw",
              index_dir="data/processed")
    capsys.readouterr()

    # 2. تحضير Dataset فيها سؤال ومصدر صحيح
    dataset = RagDataset(
        rag_questions=[
            AnsweredQuestion(
                question_id="q1",
                question="schedule_batch_requests",
                sources=[
                    MinimalSource(
                        file_path="data/raw/vllm-0.10.1/scheduler.py",
                        first_character_index=0,
                        last_character_index=len(content),
                    )
                ],
                answer="Schedules batch requests.",
            )
        ]
    )
    dataset_file = tmp_path / "dataset_test.json"
    dataset_file.write_text(
        dataset.model_dump_json(indent=2), encoding="utf-8")

    # 3. تجربة search_dataset
    out_dir = "data/output/search_results"
    cli.search_dataset(
        dataset_path=str(dataset_file),
        k=5,
        index_dir="data/processed",
        save_directory=out_dir,
    )
    saved_file = Path(out_dir) / "dataset_test.json"
    assert saved_file.is_file()
    loaded_res = StudentSearchResults.model_validate_json(
        saved_file.read_text(encoding="utf-8")
    )
    assert loaded_res.k == 5
    assert len(loaded_res.search_results) == 1
    capsys.readouterr()

    # 4. تجربة evaluate على الملف اللي خرج
    cli.evaluate(
        student_search_results_path=str(saved_file),
        dataset_path=str(dataset_file),
    )
    eval_out = capsys.readouterr().out
    assert "Recall@1: 1.0000" in eval_out
    assert "Recall@3: 1.0000" in eval_out
    assert "Recall@5: 1.0000" in eval_out
