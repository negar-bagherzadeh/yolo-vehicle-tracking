"""Line-crossing counting logic for tracked objects.

This module is deliberately dependency-free (pure Python) so the counting
behaviour can be unit-tested without a detector, a tracker, or a video.

A ``LineCrossingCounter`` watches the centroids of tracked objects frame by
frame. When a track's centroid crosses a straight counting line in the
configured direction, that track is counted exactly once, under its class
name. Later crossings by the same track (for example a vehicle that stops
on the line and jitters back and forth) are ignored.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, Hashable, Tuple

# Which sign change counts as a crossing, per orientation and direction.
# Coordinates follow image convention: x grows to the right, y grows down.
# A horizontal line is ``y = line_position``; a vertical line is
# ``x = line_position``. Side -1 means "before" the line (above / left of
# it), side +1 means "after" it (below / right of it).
_DIRECTIONS = {
    ("horizontal", "down"): (-1, 1),
    ("horizontal", "up"): (1, -1),
    ("vertical", "right"): (-1, 1),
    ("vertical", "left"): (1, -1),
}


class LineCrossingCounter:
    """Count tracked objects crossing a line once, per class.

    Args:
        line_position: Coordinate of the counting line. For a horizontal
            line this is the y value; for a vertical line the x value.
            Use the same units as the centroids you pass in (pixels, or a
            normalised 0-1 fraction if your centroids are normalised).
        orientation: ``"horizontal"`` or ``"vertical"``.
        direction: Which way a crossing must go to be counted. Horizontal
            lines accept ``"down"`` (default) or ``"up"``; vertical lines
            accept ``"right"`` (default for vertical is ``"right"``) or
            ``"left"``. If omitted, ``"down"`` is used for horizontal
            lines and ``"right"`` for vertical lines.
    """

    def __init__(
        self,
        line_position: float,
        orientation: str = "horizontal",
        direction: str | None = None,
    ) -> None:
        if orientation not in ("horizontal", "vertical"):
            raise ValueError(
                f"orientation must be 'horizontal' or 'vertical', got {orientation!r}"
            )
        if direction is None:
            direction = "down" if orientation == "horizontal" else "right"
        key = (orientation, direction)
        if key not in _DIRECTIONS:
            valid = [d for (o, d) in _DIRECTIONS if o == orientation]
            raise ValueError(
                f"direction for a {orientation} line must be one of {valid}, "
                f"got {direction!r}"
            )
        self.line_position = float(line_position)
        self.orientation = orientation
        self.direction = direction
        self._from_side, self._to_side = _DIRECTIONS[key]
        self._last_side: Dict[Hashable, int] = {}
        self._counted_ids: set[Hashable] = set()
        self._counts: Counter[str] = Counter()

    def _side(self, centroid: Tuple[float, float]) -> int:
        """Return -1, 0 or +1 for which side of the line a centroid is on."""
        x, y = centroid
        value = y if self.orientation == "horizontal" else x
        if value < self.line_position:
            return -1
        if value > self.line_position:
            return 1
        return 0

    def update(
        self,
        track_id: Hashable,
        class_name: str,
        centroid: Tuple[float, float],
    ) -> bool:
        """Register one track observation for the current frame.

        Args:
            track_id: Stable identity of the track (from the tracker).
            class_name: Detected class, e.g. ``"car"`` or ``"truck"``.
            centroid: ``(x, y)`` centre of the object's bounding box.

        Returns:
            ``True`` if this observation caused the track to be counted,
            ``False`` otherwise.
        """
        side = self._side(centroid)
        previous_side = self._last_side.get(track_id)
        self._last_side[track_id] = side

        if track_id in self._counted_ids:
            return False
        if previous_side is None:
            # First time we see this track: nothing to cross from yet.
            return False

        crossed = (
            previous_side == self._from_side and side == self._to_side
        ) or (
            # Track first appeared exactly on the line, then moved off it
            # in the counting direction.
            previous_side == 0 and side == self._to_side
        )
        if not crossed:
            return False

        self._counted_ids.add(track_id)
        self._counts[class_name] += 1
        return True

    @property
    def counts(self) -> Dict[str, int]:
        """Per-class counts so far, as a plain dict copy."""
        return dict(self._counts)

    @property
    def total(self) -> int:
        """Total number of counted tracks across all classes."""
        return sum(self._counts.values())

    def reset(self) -> None:
        """Forget all tracks and counts, keeping the line configuration."""
        self._last_side.clear()
        self._counted_ids.clear()
        self._counts.clear()
