"""Explain where the retriever misses (run from the project root).

Usage: uv run python scripts/misses.py <AnsweredQuestions dataset json>
"""

import sys
from collections import Counter
from pathlib import Path

from rag.evaluator import Evaluator
from rag.model import AnsweredQuestion, RagDataset
from rag.retriever import Retriever
from rag.tokenizer import CodeTokenizer

K, DEEP = 5, 50

dataset = RagDataset.model_validate_json(Path(sys.argv[1]).read_text(encoding="utf-8"))
retriever = Retriever(Path("data/processed"), CodeTokenizer())
evaluator = Evaluator()
reasons: Counter[str] = Counter()
misses = []
for question in dataset.rag_questions:
    if not isinstance(question, AnsweredQuestion):
        continue
    found = retriever.search(question.question, DEEP)
    for source in question.sources:
        hit = next(
            (r for r, f in enumerate(found, 1) if evaluator.is_hit(f, source)),
            None,
        )
        same_file = next(
            (r for r, f in enumerate(found, 1) if f.file_path == source.file_path),
            None,
        )
        if hit is not None and hit <= K:
            reasons["found in top 5"] += 1
            continue
        if hit is not None:
            reason = f"right place, ranked {hit} (6-{DEEP})"
        elif same_file is not None and same_file <= K:
            reason = "right file in top 5, wrong part of it"
        elif same_file is not None:
            reason = f"right file ranked {same_file} (6-{DEEP}), wrong part"
        else:
            reason = f"right file not in the top {DEEP}"
        reasons[reason] += 1
        misses.append((reason, question.question, source))

total = sum(reasons.values())
print(f"{total} correct sources")
for reason, count in reasons.most_common():
    print(f"  {count:4d}  {reason}")
print("\nFirst misses:")
for reason, text, source in misses[:10]:
    print(f"- [{reason}] {text[:80]}")
    print(
        f"    expected {source.file_path} "
        f"[{source.first_character_index}:{source.last_character_index}]"
    )
