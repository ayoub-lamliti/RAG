from collections.abc import Sequence

from .model import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)


def overlap_ratio(first: MinimalSource, second: MinimalSource) -> float:
    """Intersection over union of two character ranges (end exclusive)."""


class Evaluator:
    def __init__(self):
        pass