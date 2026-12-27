import pytest

pytest.importorskip("torch")
from amner.inference import split_windows  # noqa: E402


@pytest.mark.parametrize("lengths,limit", [([1] * 10, 20), ([2] * 500, 254), ([1, 7, 3] * 200, 100), ([300, 1, 300], 254)])
def test_windows_cover_every_word_and_advance(lengths, limit):
    w = split_windows(lengths, limit)
    assert w[0][0] == 0 and w[-1][1] == len(lengths)
    for (a, b), (c, d) in zip(w, w[1:]):
        assert a < c <= b < d
    assert all(sum(lengths[a:b]) <= limit or b - a == 1 for a, b in w)


def test_empty():
    assert split_windows([], 10) == []
