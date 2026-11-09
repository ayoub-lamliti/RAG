from collections.abc import Sequence

from .model import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)


def overlap_ratio(first: MinimalSource, second: MinimalSource) -> float:
    """Intersection over union of two character ranges (end exclusive)."""
    intersection = (min(first.last_character_index, second.last_character_index) -
                    max(first.first_character_index, second.first_character_index))
    if intersection <= 0:
        return 0.0
    union = ((first.last_character_index - first.first_character_index) +
             (second.last_character_index - second.first_character_index)
             - intersection)

    return intersection / union if union > 0 else 0.0


class Evaluator:
    def __init__(self):
        iou_threshold: int = 0.05

    def is_hit(self):
        ...
