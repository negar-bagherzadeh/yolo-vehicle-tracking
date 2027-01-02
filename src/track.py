"""Command-line entry point for YOLO vehicle detection + tracking.

The detector finds vehicles in each frame, the tracker (ByteTrack, via
ultralytics) gives each vehicle a stable ``track_id`` across frames, and
``LineCrossingCounter`` counts a vehicle once when its centroid crosses
the counting line.

Heavy dependencies (ultralytics, OpenCV) are imported lazily inside
``main`` so that importing this module — and running the test suite for
the counting logic — does not require them to be installed.

Usage:

    python -m src.track --source traffic.mp4 --model yolov8n.pt \
        --line 0.6 --output annotated.mp4
"""

from __future__ import annotations

import argparse
import sys

# COCO class ids for the vehicles we count. Everything else the model
# detects (people, traffic lights, ...) is ignored.
VEHICLE_CLASS_IDS = [2, 3, 5, 7]  # car, motorcycle, bus, truck


def _line_fraction(value: str) -> float:
    """argparse type: the counting line must lie inside the frame."""
    fraction = float(value)
    if not 0.0 < fraction < 1.0:
        raise argparse.ArgumentTypeError(
            f"--line must be between 0 and 1, got {fraction}"
        )
    return fraction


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
        type=_line_fraction,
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
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show the annotated frames in a window while processing "
        "(press q to stop).",
    )
    return parser.parse_args(argv)


def centroid(xyxy: tuple[float, float, float, float]) -> tuple[float, float]:
    """Centre point of a bounding box given as (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = xyxy
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _draw(cv2, frame, boxes, counter, line_fraction, orientation):
    """Draw boxes, track ids, the counting line and the running counts."""
    height, width = frame.shape[:2]
    if orientation == "horizontal":
        y = int(line_fraction * height)
        cv2.line(frame, (0, y), (width, y), (0, 0, 255), 2)
    else:
        x = int(line_fraction * width)
        cv2.line(frame, (x, 0), (x, height), (0, 0, 255), 2)

    for x1, y1, x2, y2, track_id, class_name in boxes:
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)),
                      (0, 255, 0), 2)
        label = f"#{track_id} {class_name}" if track_id is not None \
            else class_name
        cv2.putText(frame, label, (int(x1), max(0, int(y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    counts_text = "  ".join(
        f"{name}: {count}" for name, count in sorted(counter.counts.items())
    ) or "no vehicles counted yet"
    cv2.putText(frame, counts_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    return frame


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # Lazy imports: keep module import (and the tests) dependency-light.
    try:
        import cv2
        from ultralytics import YOLO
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

    # A numeric source is a camera index; anything else is a file path.
    source = int(args.source) if args.source.isdigit() else args.source
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        print(f"Could not open source: {args.source}", file=sys.stderr)
        return 1

    model = YOLO(args.model)
    writer = None
    frames = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames += 1
            height, width = frame.shape[:2]

            # persist=True keeps the tracker state between frames, so a
            # vehicle keeps the same track_id for its whole lifetime.
            results = model.track(
                frame,
                persist=True,
                classes=VEHICLE_CLASS_IDS,
                verbose=False,
            )[0]

            boxes = []
            if results.boxes is not None and len(results.boxes) > 0:
                xyxy = results.boxes.xyxy.tolist()
                class_ids = results.boxes.cls.tolist()
                # ids is None when the tracker has not confirmed any
                # track yet; those detections are drawn but not counted.
                track_ids = (
                    results.boxes.id.tolist()
                    if results.boxes.id is not None
                    else [None] * len(xyxy)
                )
                for box, class_id, track_id in zip(
                        xyxy, class_ids, track_ids):
                    class_name = results.names[int(class_id)]
                    if track_id is not None:
                        cx, cy = centroid(tuple(box))
                        # Normalise to 0-1 so the centroid is in the
                        # same units as the --line fraction.
                        counter.update(
                            int(track_id), class_name,
                            (cx / width, cy / height),
                        )
                    boxes.append(
                        (*box, int(track_id) if track_id is not None
                         else None, class_name)
                    )

            annotated = _draw(cv2, frame, boxes, counter,
                              args.line, args.orientation)

            if args.output:
                if writer is None:
                    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
                    writer = cv2.VideoWriter(
                        args.output,
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        (width, height),
                    )
                writer.write(annotated)

            if args.show:
                cv2.imshow("YOLO vehicle tracking", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    print(f"Processed {frames} frames.")
    for class_name, count in sorted(counter.counts.items()):
        print(f"{class_name}: {count}")
    print(f"total: {counter.total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
