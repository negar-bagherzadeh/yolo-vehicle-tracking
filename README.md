# YOLO Vehicle Detection + Tracking with Line-Crossing Counting

Detect vehicles in a traffic video with YOLO, track them across frames so
each vehicle keeps a stable identity, and count how many cross a line in
the frame — per class (cars, trucks, buses, motorcycles).


No detection results are claimed yet — the detector has not been run as
part of this repository so far. Numbers will be added here only once they
are measured on a real clip.

## Problem

Counting traffic by hand from video is slow and error-prone. A common
building block for traffic analysis is: detect vehicles, track each one
over time, and count a vehicle once when it crosses a virtual line (for
example at an intersection entry). The tricky part is not the detection —
it is making sure the same vehicle is never counted twice when it stops
on the line, jitters, or crosses back and forth.


## Roadmap

- [ ] Scaffold: structure, CLI skeleton, counting logic + tests
- [ ] Wire the inference loop: `model.track(..., persist=True)`, feed
      centroids into the counter
- [ ] Draw boxes, track IDs, counting line and per-class counts;
      write annotated output video
- [ ] Run on a short public traffic clip; add a demo GIF and measured
      counts to this README
- [ ] speed estimation from centroid displacement, CSV export
      of counts per minute



## Author

Negar Bagherzadeh

