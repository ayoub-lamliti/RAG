import pytest

from rag.evaluator import intersection_length


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ((0, 100), (0, 100), 100),
        ((0, 100), (50, 150), 50),
        ((50, 150), (0, 100), 50),
        ((0, 200), (80, 120), 40),
        ((80, 120), (0, 200), 40),
        ((0, 100), (0, 30), 30),
        ((70, 100), (0, 100), 30),
        ((0, 100), (99, 200), 1),
        ((0, 6000), (5696, 5736), 40),
        ((0, 100), (100, 200), 0),
        ((100, 200), (0, 100), 0),
        ((0, 60), (120, 200), 0),
        ((120, 200), (0, 60), 0),
    ],
)
def test_known_cases(
    first: tuple[int, int], second: tuple[int, int], expected: int
) -> None:
    assert intersection_length(*first, *second) == expected


def test_result_is_an_integer() -> None:
    assert isinstance(intersection_length(0, 100, 50, 150), int)


def test_every_small_pair_of_ranges() -> None:
    ranges = [(s, e) for s in range(7) for e in range(s + 1, 8)]
    for first in ranges:
        for second in ranges:
            result = intersection_length(*first, *second)
            assert result == intersection_length(*second, *first)
            assert 0 <= result <= min(first[1] - first[0], second[1] - second[0])
            shared = set(range(*first)) & set(range(*second))
            assert result == len(shared)