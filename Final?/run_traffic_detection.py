"""Run the DIP traffic pipeline locally.

Run: python run_traffic_detection.py --video traffic_video3.mp4
First run: draw each incoming lane polygon on the first video frame.
Mouse: left-click polygon corners. ENTER finishes a lane; U undo; S save;
Q skips lane calibration. Lane polygons should cover the approach area up to
and including the stop line. Each new camera/view needs its own calibration.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from vehicle_detection import VehicleDetector

CONFIG_FILE = "lane_config.json"


def point_in_polygon(point, polygon):
    return len(polygon) >= 3 and cv2.pointPolygonTest(
        np.asarray(polygon, dtype=np.int32), point, False) >= 0


def lane_for_detection(box, lanes):
    # Bottom-centre approximates where the vehicle touches the road.
    point = (float(box["x"] + box["w"] // 2), float(box["y"] + box["h"]))
    for name, polygon in lanes.items():
        if point_in_polygon(point, polygon):
            return name
    return None


def load_lanes(path, size):
    path = Path(path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("frame_size") != list(size):
            print("Saved lane calibration is for a different resolution; recalibrate.")
            return None
        return data.get("lanes", {})
    except (OSError, ValueError, TypeError):
        print("Lane configuration could not be read; recalibrating.")
        return None


def calibrate_lanes(frame, size):
    lanes, points, lane_number = {}, [], 1
    window = "Lane calibration"

    def draw():
        canvas = frame.copy()
        for name, poly in lanes.items():
            p = np.asarray(poly, dtype=np.int32)
            cv2.polylines(canvas, [p], True, (0, 200, 255), 2)
            cv2.putText(canvas, name, tuple(poly[0]), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 200, 255), 2)
        for p in points:
            cv2.circle(canvas, tuple(p), 5, (0, 255, 0), -1)
        if len(points) > 1:
            cv2.polylines(canvas, [np.asarray(points, np.int32)], False, (0, 255, 0), 2)
        cv2.putText(canvas, f"Drawing Lane {lane_number}: click polygon corners",
                    (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(canvas, "ENTER finish lane | U undo | S save | Q skip",
                    (15, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        return canvas

    def mouse(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append([int(x), int(y)])

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, mouse)
    while True:
        cv2.imshow(window, draw())
        key = cv2.waitKey(30) & 0xFF
        if key == ord('u') and points:
            points.pop()
        elif key in (10, 13):
            if len(points) >= 3:
                lanes[f"Lane {lane_number}"] = points.copy()
                points.clear()
                lane_number += 1
        elif key == ord('s'):
            if len(points) >= 3:
                lanes[f"Lane {lane_number}"] = points.copy()
            break
        elif key == ord('q'):
            lanes = {}
            break
    cv2.destroyWindow(window)
    if lanes:
        Path(CONFIG_FILE).write_text(json.dumps(
            {"frame_size": list(size), "lanes": lanes}, indent=2), encoding="utf-8")
        print(f"Saved lane calibration: {CONFIG_FILE}")
    return lanes


class CentroidTracker:
    """Lightweight nearest-centroid association; IDs are approximate, not a detector."""
    def __init__(self, max_distance=65, max_disappeared=12):
        self.max_distance = max_distance
        self.max_disappeared = max_disappeared
        self.next_id = 1
        self.tracks = {}

    @staticmethod
    def center(box):
        return (box["x"] + box["w"] / 2.0, box["y"] + box["h"] / 2.0)

    def update(self, detections):
        centers = [self.center(d) for d in detections]
        unmatched = set(range(len(centers)))
        for tid, track in list(self.tracks.items()):
            if not unmatched:
                track["missed"] += 1
                continue
            ox, oy = track["center"]
            options = sorted((np.hypot(centers[i][0] - ox, centers[i][1] - oy), i)
                             for i in unmatched)
            distance, index = options[0]
            if distance <= self.max_distance:
                track.update(center=centers[index], box=detections[index], missed=0)
                unmatched.remove(index)
            else:
                track["missed"] += 1
        for index in unmatched:
            self.tracks[self.next_id] = {"center": centers[index],
                                         "box": detections[index], "missed": 0}
            self.next_id += 1
        self.tracks = {tid: t for tid, t in self.tracks.items()
                       if t["missed"] <= self.max_disappeared}
        return self.tracks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default="traffic_video3.mp4")
    parser.add_argument("--output", default="traffic_output.mp4")
    parser.add_argument("--no-calibration", action="store_true")
    parser.add_argument("--display", action="store_true")
    args = parser.parse_args()

    if not Path(args.video).is_file():
        raise SystemExit(f"Input video not found: {Path(args.video).resolve()}")
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, first = cap.read()
    if not ok or width <= 0 or height <= 0:
        cap.release()
        raise SystemExit("Video has no readable frames or invalid dimensions.")

    lanes = load_lanes(CONFIG_FILE, (width, height))
    if lanes is None and not args.no_calibration:
        lanes = calibrate_lanes(first, (width, height))
    lanes = lanes or {}
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise SystemExit("Could not create output video. Check the output path.")

    detector, tracker = VehicleDetector(), CentroidTracker()
    frame_count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            detections, _ = detector(frame)
            tracks = tracker.update(detections)
            lane_track_ids = {name: set() for name in lanes}

            for name, poly in lanes.items():
                pts = np.asarray(poly, dtype=np.int32)
                cv2.polylines(frame, [pts], True, (0, 200, 255), 2)
                cv2.putText(frame, name, tuple(poly[0]), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (0, 200, 255), 2)

            for tid, track in tracks.items():
                if track["missed"]:
                    continue
                box = track["box"]
                lane = lane_for_detection(box, lanes) if lanes else None
                if lane:
                    lane_track_ids[lane].add(tid)
                x, y, w, h = box["x"], box["y"], box["w"], box["h"]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                label = f"ID {tid}" if lane is None else f"{lane} | ID {tid}"
                cv2.putText(frame, label, (x, max(20, y - 7)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            cv2.putText(frame, f"Current detections: {len(detections)}", (18, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            y_text = 65
            for name in lanes:
                cv2.putText(frame, f"{name}: {len(lane_track_ids[name])} vehicles",
                            (18, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            (0, 255, 255), 2)
                y_text += 27

            writer.write(frame)
            frame_count += 1
            if args.display:
                cv2.imshow("DIP Traffic Meter", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            if frame_count % 250 == 0:
                print(f"Processed {frame_count} frames...")
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    print(f"Processed {frame_count} frames. Output: {Path(args.output).resolve()}")
    if not lanes:
        print("No lane polygons configured; lane counts are not shown.")


if __name__ == "__main__":
    main()
