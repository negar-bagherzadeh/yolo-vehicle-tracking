"""Command-line entry point for YOLO vehicle detection + tracking.

Status: skeleton. Argument parsing and the counting logic are in place;
the inference loop itself is the next step (see the TODO in ``main``).

Heavy dependencies (ultralytics, OpenCV) are imported lazily inside
``main`` so that importing this module — and running the test suite —
does not require them to be installed.

Planned usage once the loop is wired up:

    python -m src.track --source traffic.mp4 --model yolov8n.pt \
        --line 0.6 --output annotated.mp4
"""

from __future__ import annotations

import argparse
import sys


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Detect and track vehicles with YOLO and count how many "
            "cross a line in the frame."
        )
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Video file path, or camera index (default: 0, the webcam).",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLO weights to use (default: yolov8n.pt). "
        "Weights are downloaded by ultralytics on first use and are "
        "not committed to this repository.",
    )
    parser.add_argument(
        "--line",
        type=float,
        default=0.6,
        help="Counting-line position as a fraction of frame height "
        "(horizontal) or width (vertical), 0-1 (default: 0.6).",
    )
    parser.add_argument(
        "--orientation",
        choices=["horizontal", "vertical"],
        default="horizontal",
        help="Counting-line orientation (default: horizontal).",
    )
    parser.add_argument(
        "--direction",
        choices=["down", "up", "right", "left"],
        default=None,
        help="Crossing direction to count. Defaults to 'down' for a "
        "horizontal line and 'right' for a vertical line.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path for the annotated output video.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # Lazy imports: keep module import (and the tests) dependency-light.
    try:
        import cv2  # noqa: F401  (used by the inference loop below)
        from ultralytics import YOLO  # noqa: F401
    except ImportError as exc:
        print(
            "Missing dependency: install the project requirements first "
            "with `pip install -r requirements.txt`.",
            file=sys.stderr,
        )
        print(f"Import error: {exc}", file=sys.stderr)
        return 1

    from src.counter import LineCrossingCounter

    counter = LineCrossingCounter(
        line_position=args.line,
        orientation=args.orientation,
        direction=args.direction,
    )
    _ = counter  # will be fed centroids by the inference loop

    # TODO(next step): wire up the inference loop.
    #   1. Open the source with cv2.VideoCapture (int(args.source) if it
    #      is a camera index, otherwise the file path).
    #   2. Load the detector: model = YOLO(args.model).
    #   3. Per frame, run tracking so identities persist across frames,
    #      e.g. results = model.track(frame, persist=True).
    #   4. For each tracked box, compute the centroid, normalise it by
    #      frame width/height, and call
    #      counter.update(track_id, class_name, centroid).
    #   5. Draw boxes, track ids, the counting line and per-class
    #      counts on the frame; write to --output if given.
    #   6. On exit, print counter.counts and counter.total.
    print(
        "Skeleton only: argument parsing and counting logic are ready, "
        "the YOLO inference loop is the next step."
    )
    print(f"source={args.source} model={args.model} line={args.line} "
          f"orientation={args.orientation} direction={args.direction} "
          f"output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
