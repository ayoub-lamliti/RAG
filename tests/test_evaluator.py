import pytest

from rag.evaluator import Evaluator, overlap_ratio
from rag.model import (
    AnsweredQuestion,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    UnansweredQuestion,
)

PREFIX = "data/raw/vllm-0.10.1/"


def src(path: str, first: int, last: int) -> MinimalSource:
    return MinimalSource(
        file_path=PREFIX + path,
        first_character_index=first,
        last_character_index=last,
    )


def question(qid: str, *sources: MinimalSource) -> AnsweredQuestion:
    return AnsweredQuestion(
        question_id=qid, question="?", sources=list(sources), answer="a"
    )


def results(**by_id: list[MinimalSource]) -> StudentSearchResults:
    return StudentSearchResults(
        search_results=[
            MinimalSearchResults(question_id=qid, question="?", retrieved_sources=found)
            for qid, found in by_id.items()
        ],
        k=10,
    )


@pytest.mark.parametrize(
    ("other", "expected"),
    [
        ((0, 100), 1.0),
        ((50, 150), 1 / 3),
        ((100, 200), 0.0),
        ((200, 300), 0.0),
        ((0, 10), 0.1),
    ],
)
def test_overlap_ratio(other: tuple[int, int], expected: float) -> None:
    ratio = overlap_ratio(src("a.py", 0, 100), src("a.py", *other))
    assert ratio == pytest.approx(expected)


def test_a_hit_needs_the_same_file() -> None:
    evaluator = Evaluator()
    assert evaluator.is_hit(src("a.py", 0, 100), src("a.py", 0, 100))
    assert not evaluator.is_hit(src("b.py", 0, 100), src("a.py", 0, 100))


def test_overlap_threshold() -> None:
    evaluator = Evaluator()
    assert not evaluator.is_hit(src("a.py", 95, 195), src("a.py", 0, 100))
    assert evaluator.is_hit(src("a.py", 90, 190), src("a.py", 0, 100))


def test_recall_on_the_worked_example() -> None:
    truth = RagDataset(
        rag_questions=[
            question("q1", src("docs/server.md", 1000, 1400)),
            question("q2", src("config.py", 5000, 5600), src("docs/args.md", 200, 500)),
            question("q3", src("docs/lora.md", 0, 1500)),
            question("q4", src("docs/quant.md", 800, 1300)),
        ]
    )
    found = results(
        q1=[src("docs/server.md", 800, 2000)],
        q2=[src("config.py", 4800, 6800), src("arg_utils.py", 100, 2100)],
        q3=[src("docs/lora.md", 3000, 5000), src("docs/lora.md", 0, 2000)],
        q4=[src("../docs/quant.md", 500, 2500)],
    )
    recall = Evaluator().recall_at_k(found, truth, [1, 2])
    assert recall[1] == pytest.approx(0.375)
    assert recall[2] == pytest.approx(0.625)


def test_two_results_on_one_source_count_once() -> None:
    truth = RagDataset(
        rag_questions=[question("q1", src("a.py", 0, 100), src("b.py", 0, 100))]
    )
    found = results(q1=[src("a.py", 0, 50), src("a.py", 40, 100)])
    assert Evaluator().recall_at_k(found, truth, [5])[5] == pytest.approx(0.5)


def test_missing_question_counts_as_zero() -> None:
    truth = RagDataset(
        rag_questions=[
            question("q1", src("a.py", 0, 100)),
            question("q2", src("b.py", 0, 100)),
        ]
    )
    found = results(q1=[src("a.py", 0, 100)])
    assert Evaluator().recall_at_k(found, truth, [5])[5] == pytest.approx(0.5)


def test_k_larger_than_the_results() -> None:
    truth = RagDataset(rag_questions=[question("q1", src("a.py", 0, 100))])
    found = results(q1=[src("a.py", 0, 100)])
    assert Evaluator().recall_at_k(found, truth, [10])[10] == 1.0


def test_dataset_without_answers_is_rejected() -> None:
    truth = RagDataset(rag_questions=[UnansweredQuestion(question="?")])
    with pytest.raises(ValueError):
        Evaluator().recall_at_k(results(), truth, [5])


def test_dataset_json_keeps_the_right_types() -> None:
    text = (
        '{"rag_questions": ['
        '{"question_id": "a", "question": "q", "sources": [{"file_path": "p",'
        ' "first_character_index": 0, "last_character_index": 5}],'
        ' "answer": "x"},'
        '{"question_id": "b", "question": "q"}]}'
    )
    first, second = RagDataset.model_validate_json(text).rag_questions
    assert isinstance(first, AnsweredQuestion)
    assert isinstance(second, UnansweredQuestion)
    assert not isinstance(second, AnsweredQuestion)
