import pytest
from rag.model import (
    AnsweredQuestion,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    UnansweredQuestion,
)
from rag.evaluator import Evaluator


def src(path: str, start: int, end: int) -> MinimalSource:
    return MinimalSource(
        file_path=f"data/raw/vllm-0.10.1/{path}",
        first_character_index=start,
        last_character_index=end,
    )


def test_recall_at_k_full_logic():
    ev = Evaluator(iou_threshold=0.05)

    # داتاسيت فيها 4 ديال الأسئلة:
    # q1: عندو جوج مصادر صحيحة
    q1 = AnsweredQuestion(
        question_id="q1",
        question="How does X work?",
        sources=[src("a.py", 0, 100), src("b.py", 0, 100)],
        answer="It works.",
    )
    # q2: عندو مصدر واحد صحيح (الطالب غينسى ما يجاوبش عليه)
    q2 = AnsweredQuestion(
        question_id="q2",
        question="Where is Y?",
        sources=[src("c.py", 0, 100)],
        answer="In c.py.",
    )
    # q3: سؤال بلا جواب (خاصو يتجاهل وما يدخلش فـ المقام)
    q3 = UnansweredQuestion(question_id="q3", question="Unanswered?")
    # q4: سؤال مجاوب ولكن بلا مصادر (خاصو حتى هو يتجاهل)
    q4 = AnsweredQuestion(
        question_id="q4", question="No sources?", sources=[], answer="None"
    )

    truth = RagDataset(rag_questions=[q1, q2, q3, q4])

    # نتائج الطالب فيها غير q1 (q2 ناقص):
    # النتيجة اللولة قاصت a.py، النتيجة التانية غلط، النتيجة التالتة قاصت b.py
    student_q1 = MinimalSearchResults(
        question_id="q1",
        question="How does X work?",
        retrieved_sources=[
            src("a.py", 0, 50),
            src("wrong.py", 0, 50),
            src("b.py", 0, 50),
        ],
    )
    results = StudentSearchResults(search_results=[student_q1], k=3)

    # الحساب المتوقع (عدد الأسئلة الصالحة هو 2: q1 و q2 فقط):
    # فـ k=1: q1 جاب 1/2 = 0.5 | q2 جاب 0.0 -> المعدل = (0.5 + 0.0) / 2 = 0.25
    # فـ k=3: q1 جاب 2/2 = 1.0 | q2 جاب 0.0 -> المعدل = (1.0 + 0.0) / 2 = 0.50
    scores = ev.recall_at_k(results, truth, ks=[1, 3])
    assert scores[1] == pytest.approx(0.25)
    assert scores[3] == pytest.approx(0.50)


def test_recall_at_k_empty_raises():
    ev = Evaluator()
    truth = RagDataset(rag_questions=[UnansweredQuestion(question="Empty?")])
    results = StudentSearchResults(search_results=[], k=5)

    with pytest.raises(ValueError, match="no question with sources"):
        ev.recall_at_k(results, truth, ks=[1, 5])
