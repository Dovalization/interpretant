"""DeBERTa's target window on synthetic offsets; the encoder's weights are not loaded here."""

from __future__ import annotations

import pytest

from interpretant.drift.pairs import target_window


def test_the_target_window_covers_the_word_and_centres_long_sequences() -> None:
    offsets = [(i * 5, i * 5 + 4) for i in range(100)]
    assert target_window(offsets[:10], 20, 24, 50) == (0, 10, 4, 5)
    first, last, t_first, t_last = target_window(offsets, 250, 259, 20)
    assert (t_first, t_last) == (50, 52)
    assert last - first == 20 and first <= t_first and t_last <= last
    with pytest.raises(ValueError):
        target_window(offsets, 1000, 1004, 20)
