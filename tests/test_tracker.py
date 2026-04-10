from __future__ import annotations

from anima_malinois.detector import Detection
from anima_malinois.tracker import SimpleCentroidTracker


def test_tracker_keeps_single_id_for_smooth_motion():
    tracker = SimpleCentroidTracker(max_age=5, max_center_dist=30.0)

    frames = [
        [Detection((10.0, 10.0, 20.0, 20.0), conf=0.9, cls=0)],
        [Detection((12.0, 11.0, 22.0, 21.0), conf=0.9, cls=0)],
        [Detection((15.0, 13.0, 25.0, 23.0), conf=0.9, cls=0)],
    ]
    ids = []
    for dets in frames:
        tracks = tracker.update(dets)
        ids.append(tracks[0].track_id)

    assert ids[0] == ids[1] == ids[2]
