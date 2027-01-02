# YOLO Vehicle Detection + Tracking with Line-Crossing Counting

Detect vehicles in a traffic video with YOLO, track them across frames so
each vehicle keeps a stable identity, and count how many cross a line in
the frame — per class (cars, trucks, buses, motorcycles).

## Status

Built in small daily steps:

- ✅ Project structure, CLI argument parsing (`src/track.py`)
- ✅ Line-crossing counting logic (`src/counter.py`), pure Python and
  covered by unit tests
- ✅ YOLO inference + tracking loop wired up: per-frame detection,
  ByteTrack identities via ultralytics, centroids fed into the counter,
  annotated output video written when `--output` is given
- ⏳ Demo GIF and measured results on a real traffic clip (next step)

No detection results are claimed yet — numbers will be added here only
once they are measured on a real clip.

## Problem

Counting traffic by hand from video is slow and error-prone. A common
building block for traffic analysis is: detect vehicles, track each one
over time, and count a vehicle once when it crosses a virtual line (for
example at an intersection entry). The tricky part is not the detection —
it is making sure the same vehicle is never counted twice when it stops
on the line, jitters, or crosses back and forth.

## Method

1. **Detect** vehicles per frame with a YOLO model (via
   [ultralytics](https://github.com/ultralytics/ultralytics)).
2. **Track** detections across frames so each vehicle has a stable
   `track_id`.
3. **Count** with `LineCrossingCounter`: it watches each track's
   centroid and counts the track exactly once when the centroid crosses
   the counting line in the configured direction, keeping per-class
   totals. Repeated crossings by the same track are ignored.

The counter is deliberately dependency-free pure Python, so its
behaviour (both directions, horizontal/vertical lines, no double
counting, tracks starting on the line) is unit-tested without needing a
model, weights, or a video.

## Roadmap

- [x] Scaffold: structure, CLI skeleton, counting logic + tests
- [x] Wire the inference loop: `model.track(..., persist=True)`, feed
      centroids into the counter
- [x] Draw boxes, track IDs, counting line and per-class counts;
      write annotated output video
- [ ] Run on a short public traffic clip; add a demo GIF and measured
      counts to this README
- [ ] Optional: speed estimation from centroid displacement, CSV export
      of counts per minute

## How to run the tests

The tests only need pytest:

```bash
pip install pytest
python -m pytest
```

## How to run the tracker

```bash
pip install -r requirements.txt
python -m src.track --source traffic.mp4 --model yolov8n.pt \
    --line 0.6 --output annotated.mp4
```

`--line` is the counting-line position as a fraction of frame height
(horizontal line) or width (vertical line). Model weights are downloaded
by ultralytics on first use and are not committed to this repository
(see `.gitignore`); bring your own traffic clip.

## Project structure

```
src/
  counter.py   # LineCrossingCounter: pure-Python counting logic
  track.py     # CLI entry point: YOLO detection + tracking loop
tests/
  test_counter.py
```

## Author

Negar Bagherzadeh

## License

MIT — see [LICENSE](LICENSE).
