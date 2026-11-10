import pytest
from rag.model import MinimalSource
from rag.evaluator import Evaluator

def src(path: str, start: int, end: int) -> MinimalSource:
    return MinimalSource(
        file_path=f"data/raw/vllm-0.10.1/{path}",
        first_character_index=start,
        last_character_index=end,
    )

def test_is_hit_file_and_threshold():
    ev = Evaluator(iou_threshold=0.2)
    correct = src("a.py", 0, 100)
    
    # نفس الملف وتقاطع 25/100 = 0.25 >= 0.2 -> Hit
    assert ev.is_hit(src("a.py", 0, 25), correct) is True
    # نفس الملف وتقاطع 10/100 = 0.10 < 0.2 -> Miss
    assert ev.is_hit(src("a.py", 0, 10), correct) is False
    # ملف مختلف واخا نفس الأرقام بالضبط -> Miss
    assert ev.is_hit(src("b.py", 0, 100), correct) is False

def test_question_recall_no_double_counting():
    ev = Evaluator(iou_threshold=0.05)
    # عندنا جوج مصادر صحيحة فـ نفس السؤال
    c1 = src("a.py", 0, 100)
    c2 = src("b.py", 0, 100)
    correct = [c1, c2]
    
    # البحث جاب 3 ديال النتائج: الجوج اللولين بجوجهم كيقيسو غير c1، والتالتة ك تقيس c2
    r1 = src("a.py", 0, 50)
    r2 = src("a.py", 50, 100)
    r3 = src("b.py", 0, 50)
    retrieved = [r1, r2, r3]
    
    # فـ k=2: عندنا غير r1 و r2، بجوجهم قاصو غير c1 و c2 ما تقاصتش -> Recall خاصو يكون 1/2 = 0.5 (ماشي 2/2!)
    assert ev.question_recall(retrieved, correct, k=2) == pytest.approx(0.5)
    # فـ k=3: دخلات r3 وقاصت c2 -> دابا لقينا c1 و c2 بجوج -> Recall = 2/2 = 1.0
    assert ev.question_recall(retrieved, correct, k=3) == pytest.approx(1.0)