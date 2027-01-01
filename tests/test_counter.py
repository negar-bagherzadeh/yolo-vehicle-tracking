"""Tests for the pure-Python line-crossing counter.

These tests need only pytest — no detector, tracker, video, or weights.
Run from the repository root with:  python -m pytest
"""

import pytest

from src.counter import LineCrossingCounter


def test_counts_downward_crossing_of_horizontal_line():
    counter = LineCrossingCounter(line_position=100, orientation="horizontal",
                                 direction="down")
    assert counter.update(1, "car", (50, 80)) is False   # above the line
    assert counter.update(1, "car", (50, 120)) is True   # crossed downward
    assert counter.counts == {"car": 1}
    assert counter.total == 1


def test_ignores_crossing_in_the_wrong_direction():
    counter = LineCrossingCounter(line_position=100, orientation="horizontal",
                                 direction="down")
    counter.update(1, "car", (50, 120))                  # below the line
    assert counter.update(1, "car", (50, 80)) is False   # moved up: no count
    assert counter.total == 0


def test_counts_upward_crossing_when_direction_is_up():
    counter = LineCrossingCounter(line_position=100, orientation="horizontal",
                                 direction="up")
    counter.update(7, "bus", (10, 130))
    assert counter.update(7, "bus", (10, 90)) is True
    assert counter.counts == {"bus": 1}


def test_vertical_line_counts_rightward_crossing():
    counter = LineCrossingCounter(line_position=200, orientation="vertical",
                                 direction="right")
    counter.update(3, "truck", (150, 40))                # left of the line
    assert counter.update(3, "truck", (260, 40)) is True
    # A second track moving leftwards must not be counted.
    counter.update(4, "truck", (260, 60))
    assert counter.update(4, "truck", (150, 60)) is False
    assert counter.counts == {"truck": 1}


def test_same_track_is_never_counted_twice():
    counter = LineCrossingCounter(line_position=100, direction="down")
    counter.update(1, "car", (0, 50))
    assert counter.update(1, "car", (0, 150)) is True    # first crossing
    counter.update(1, "car", (0, 50))                    # back up
    assert counter.update(1, "car", (0, 150)) is False   # down again: ignored
    assert counter.counts == {"car": 1}
    assert counter.total == 1


def test_counts_are_kept_per_class():
    counter = LineCrossingCounter(line_position=100, direction="down")
    for track_id, class_name in [(1, "car"), (2, "car"), (3, "truck"),
                                 (4, "motorcycle")]:
        counter.update(track_id, class_name, (0, 20))
        counter.update(track_id, class_name, (0, 180))
    assert counter.counts == {"car": 2, "truck": 1, "motorcycle": 1}
    assert counter.total == 4


def test_track_starting_exactly_on_the_line():
    counter = LineCrossingCounter(line_position=100, direction="down")
    # First seen sitting on the line, then moves off it downward: counted.
    assert counter.update(1, "car", (0, 100)) is False
    assert counter.update(1, "car", (0, 140)) is True
    # First seen on the line, then moves off it upward: not counted.
    assert counter.update(2, "car", (0, 100)) is False
    assert counter.update(2, "car", (0, 60)) is False
    assert counter.counts == {"car": 1}


def test_track_that_never_crosses_is_not_counted():
    counter = LineCrossingCounter(line_position=100, direction="down")
    for y in (10, 40, 90, 99):
        assert counter.update(1, "car", (0, y)) is False
    assert counter.total == 0


def test_invalid_orientation_and_direction_raise():
    with pytest.raises(ValueError):
        LineCrossingCounter(line_position=100, orientation="diagonal")
    with pytest.raises(ValueError):
        LineCrossingCounter(line_position=100, orientation="horizontal",
                            direction="right")
