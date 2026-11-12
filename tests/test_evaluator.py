import pytest

from rag.evaluator import overlap_ratio
from rag.model import MinimalSource


def _src(bounds: tuple[int, int]) -> MinimalSource:
    return MinimalSource(
        file_path="data/raw/vllm-0.10.1/test.py",
        first_character_index=bounds[0],
        last_character_index=bounds[1],
    )


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ((0, 100), (0, 100), 1.0),
        ((0, 100), (50, 150), 50 / 150),
        ((50, 150), (0, 100), 50 / 150),
        ((0, 200), (80, 120), 40 / 200),
        ((80, 120), (0, 200), 40 / 200),
        ((0, 100), (0, 30), 30 / 100),
        ((70, 100), (0, 100), 30 / 100),
        ((0, 100), (99, 200), 1 / 200),
        ((0, 6000), (5696, 5736), 40 / 6000),
        ((0, 100), (100, 200), 0.0),
        ((100, 200), (0, 100), 0.0),
        ((0, 60), (120, 200), 0.0),
        ((120, 200), (0, 60), 0.0),
    ],
)
def test_known_cases(
    first: tuple[int, int], second: tuple[int, int], expected: float
) -> None:
    assert overlap_ratio(_src(first), _src(second)) == pytest.approx(expected)


def test_result_is_a_float() -> None:
    assert isinstance(overlap_ratio(_src((0, 100)), _src((50, 150))), float)


def test_every_small_pair_of_ranges() -> None:
    ranges = [(s, e) for s in range(7) for e in range(s + 1, 8)]
    for first in ranges:
        for second in ranges:
            f_src, s_src = _src(first), _src(second)
            result = overlap_ratio(f_src, s_src)
            assert result == pytest.approx(overlap_ratio(s_src, f_src))
            assert 0.0 <= result <= 1.0
            shared = set(range(*first)) & set(range(*second))
            union = set(range(*first)) | set(range(*second))
            assert result == pytest.approx(len(shared) / len(union))