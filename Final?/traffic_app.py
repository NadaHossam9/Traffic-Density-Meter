"""
Smart Traffic - density and green-light timing (integrated version).

Pipeline per frame:
    VehicleDetector (vehicle_detection.py)      -> detections
    CentroidTracker (run_traffic_detection.py)  -> tracked vehicle IDs
    lane_for_detection (run_traffic_detection.py) -> lane of each tracked vehicle
    CountSmoother / density_level / green_times / priority_order -> GUI table

Run:
    python traffic-member4.py                                   # GUI, use "Open Video" to pick a file
    python traffic-member4.py traffic_video3.mp4                # GUI, starts with this video
    python traffic-member4.py traffic_video3.mp4 --define-roi   # redraw lanes only
    python traffic-member4.py traffic_video3.mp4 --headless 300 # no window, 300 frames

Lanes are stored in lane_config.json (same file/format as run_traffic_detection.py).
"""
import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from vehicle_detection import VehicleDetector
from run_traffic_detection import (CONFIG_FILE, CentroidTracker, calibrate_lanes,
                                   lane_for_detection, load_lanes)

# CONFIG  (change numbers here, nowhere else)

LOW_MAX = 2
MEDIUM_MAX = 5

# Green-light timing (seconds)
CYCLE_TIME = 120
MIN_GREEN = 10
MAX_GREEN = 60

SMOOTH_FRAMES = 15
DISPLAY_W = 480

LANE_COLORS = [(0, 200, 0), (255, 140, 0), (200, 0, 200), (0, 180, 255), (0, 0, 255)]
DENSITY_COLORS = {"Low": "#2e9e44", "Medium": "#e0a000", "High": "#d62828"}


# 1. LANE REGIONS (ROI)  - drawing/saving/loading is done by run_traffic_detection.py

def define_roi(video_path):
    """Draw lanes on the first frame of the video and save them to lane_config.json."""
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit("Cannot read the video")
    h, w = frame.shape[:2]
    calibrate_lanes(frame, (w, h))


# 2. LANE COUNTING, DENSITY, TIMING

class CountSmoother:
    """Average of the last N frames so the numbers don't jump every frame."""

    def __init__(self, lane_names, n=SMOOTH_FRAMES):
        self.hist = {l: deque(maxlen=n) for l in lane_names}

    def update(self, counts):
        for l, c in counts.items():
            self.hist[l].append(c)
        return {l: int(round(sum(h) / len(h))) for l, h in self.hist.items()}


def density_level(count):
    if count <= LOW_MAX:
        return "Low"
    if count <= MEDIUM_MAX:
        return "Medium"
    return "High"


def green_times(counts, cycle=CYCLE_TIME, min_g=MIN_GREEN, max_g=MAX_GREEN):
    """Share the cycle between lanes in proportion to their vehicle count.
    Every lane gets at least min_g, none gets more than max_g."""
    lanes = list(counts)
    n = len(lanes)
    times = {l: float(min_g) for l in lanes}
    spare = cycle - n * min_g
    total = sum(counts.values())
    if spare > 0 and total > 0:
        for l in lanes:
            times[l] += spare * counts[l] / total
    for l in lanes:
        times[l] = min(max_g, times[l])
    return {l: int(round(t)) for l, t in times.items()}


def priority_order(counts):
    """Lane with the most vehicles gets the green light first."""
    return sorted(counts, key=lambda l: counts[l], reverse=True)


# 3. FRAME PROCESSING (one function used by both the GUI and headless mode)

class Analyzer:
    def __init__(self, first_frame, recalibrate=False):
        h, w = first_frame.shape[:2]
        self.lanes = None if recalibrate else load_lanes(CONFIG_FILE, (w, h))
        if self.lanes is None:                      # no saved lanes for this resolution
            self.lanes = calibrate_lanes(first_frame, (w, h))
        self.polys = {n: np.asarray(p, np.int32) for n, p in self.lanes.items()}
        self.detector = VehicleDetector()
        self.tracker = CentroidTracker()
        self.smoother = CountSmoother(list(self.lanes))

    def process(self, frame):
        dets, fg = self.detector(frame)
        tracks = self.tracker.update(dets)
        ids = {name: set() for name in self.lanes}     # unique vehicle IDs per lane
        assigned = []
        for tid, track in tracks.items():
            if track["missed"]:                        # not seen this frame
                continue
            lane = lane_for_detection(track["box"], self.lanes)
            if lane:
                ids[lane].add(tid)
            assigned.append((tid, track["box"], lane))
        raw = {name: len(s) for name, s in ids.items()}
        counts = self.smoother.update(raw)
        levels = {l: density_level(c) for l, c in counts.items()}
        times = green_times(counts)
        return {
            "counts": counts, "raw": raw, "levels": levels, "times": times,
            "order": priority_order(counts), "assigned": assigned,
            "annotated": self.annotate(frame, assigned, counts),
            "fg": fg,
        }

    def annotate(self, frame, assigned, counts):
        out = frame.copy()
        overlay = frame.copy()
        for i, (name, poly) in enumerate(self.polys.items()):
            col = LANE_COLORS[i % len(LANE_COLORS)]
            cv2.fillPoly(overlay, [poly], col)
        out = cv2.addWeighted(overlay, 0.18, out, 0.82, 0)
        for i, (name, poly) in enumerate(self.polys.items()):
            col = LANE_COLORS[i % len(LANE_COLORS)]
            cv2.polylines(out, [poly], True, col, 2)
            x, y = int(poly[:, 0].min()) + 6, int(poly[:, 1].min()) + 22
            cv2.putText(out, "%s: %d" % (name, counts[name]), (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        names = list(self.polys)
        for tid, d, lane in assigned:
            col = (180, 180, 180) if lane is None else LANE_COLORS[names.index(lane) % len(LANE_COLORS)]
            cv2.rectangle(out, (d["x"], d["y"]), (d["x"] + d["w"], d["y"] + d["h"]), col, 2)
            cv2.putText(out, "ID %d" % tid, (d["x"], max(15, d["y"] - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        return out


# 4. GUI
def run_gui(video_path=None):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from PIL import Image, ImageTk

    class App(tk.Tk):
        def __init__(self, path):
            super().__init__()
            self.title("Smart Traffic - Density & Green-Light Timing")
            self.path = path
            self.running = False
            self.cap = None
            self.analyzer = None
            self.job = None

            panels = ttk.Frame(self)
            panels.pack(padx=8, pady=8)
            self.lbl_orig = self._panel(panels, "Original video", 0)
            self.lbl_proc = self._panel(panels, "Processed video (lanes + vehicles)", 1)

            ctrl = ttk.Frame(self)
            ctrl.pack(pady=4)
            self.btn = ttk.Button(ctrl, text="Pause", command=self.toggle)
            self.btn.grid(row=0, column=0, padx=4)
            ttk.Button(ctrl, text="Restart", command=self.restart).grid(row=0, column=1, padx=4)
            ttk.Button(ctrl, text="Open Video", command=self.open_video).grid(row=0, column=2, padx=4)

            self.table_frame = ttk.Frame(self)
            self.table_frame.pack(padx=8, pady=6, fill="x")
            self.rows = {}
            self.lbl_next = ttk.Label(self, text="", font=("Segoe UI", 11, "bold"))
            self.lbl_next.pack(pady=(0, 8))
            if self.path:
                self.start()
            else:
                self.lbl_next.config(text="Click 'Open Video' to choose a video")

        def _panel(self, parent, title, col):
            f = ttk.LabelFrame(parent, text=title)
            f.grid(row=0, column=col, padx=6)
            lbl = ttk.Label(f)
            lbl.pack()
            return lbl

        def _build_table(self, lane_names):
            for w in self.table_frame.winfo_children():
                w.destroy()
            self.rows = {}
            heads = ["Lane", "Vehicles", "Density", "Suggested green (s)"]
            for c, h in enumerate(heads):
                ttk.Label(self.table_frame, text=h, font=("Segoe UI", 10, "bold")).grid(
                    row=0, column=c, padx=16, pady=2, sticky="w")
            for r, name in enumerate(lane_names, start=1):
                cells = [ttk.Label(self.table_frame, text=name),
                         ttk.Label(self.table_frame, text="0"),
                         tk.Label(self.table_frame, text="Low", fg="white", width=9,
                                  bg=DENSITY_COLORS["Low"]),
                         ttk.Label(self.table_frame, text="-")]
                for c, w in enumerate(cells):
                    w.grid(row=r, column=c, padx=16, pady=2, sticky="w")
                self.rows[name] = cells

        def start(self, recalibrate=False):
            self.running = False
            if not self.path:
                return
            if self.cap:
                self.cap.release()
            self.cap = cv2.VideoCapture(self.path)
            ok, frame = self.cap.read()
            if not ok:
                self.lbl_next.config(text="Cannot read video: %s" % self.path)
                return
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.analyzer = Analyzer(frame, recalibrate)
            self._build_table(list(self.analyzer.lanes))
            self.running = True
            self.btn.config(text="Pause")
            self.tick()

        def toggle(self):
            if not self.analyzer:                        # no video opened yet
                return
            self.running = not self.running
            self.btn.config(text="Pause" if self.running else "Play")
            if self.running:
                self.tick()

        def restart(self):
            self.start()

        def open_video(self):
            p = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv")])
            if p:
                self.path = p
                again = Path(CONFIG_FILE).exists() and messagebox.askyesno(
                    "Lane calibration",
                    "Draw new lanes for this video?\n\nYes = calibrate now\n"
                    "No = reuse saved lanes (only if the resolution matches)")
                self.start(recalibrate=again)

        def _show(self, label, bgr):
            h, w = bgr.shape[:2]
            s = DISPLAY_W / w
            img = cv2.resize(bgr, (DISPLAY_W, int(h * s)))
            img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            label.configure(image=img)
            label.image = img   # keep a reference

        def tick(self):
            if self.job:                                 # never run two tick loops at once
                self.after_cancel(self.job)
                self.job = None
            if not self.running:
                return
            ok, frame = self.cap.read()
            if not ok:                                   # loop the video
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
                if not ok:
                    return
            r = self.analyzer.process(frame)
            self._show(self.lbl_orig, frame)
            self._show(self.lbl_proc, r["annotated"])
            for name, cells in self.rows.items():
                cells[1].config(text=str(r["counts"][name]))
                cells[2].config(text=r["levels"][name], bg=DENSITY_COLORS[r["levels"][name]])
                cells[3].config(text="%d s" % r["times"][name])
            order = " -> ".join(r["order"])
            self.lbl_next.config(text="Green-light order: " + (
                order or "no lanes defined (press Restart or Open video to draw them)"))
            self.job = self.after(20, self.tick)

    App(video_path).mainloop()


# 5. HEADLESS MODE (testing / validation without a window)

def run_headless(video_path, n_frames):
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    if not ok:
        sys.exit("Cannot read the video")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    an = Analyzer(frame)
    i = 0
    while i < n_frames:
        ok, frame = cap.read()
        if not ok:
            break
        r = an.process(frame)
        if i % 30 == 0:
            print("frame %4d | " % i + " | ".join(
                "%s: %d (%s, %ds)" % (l, r["counts"][l], r["levels"][l], r["times"][l])
                for l in r["counts"]) + " | order: " + ",".join(r["order"]))
        i += 1
    unassigned = sum(1 for _, _, l in r["assigned"] if l is None)
    print("done. vehicles outside every lane on last frame: %d" % unassigned)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?", help="optional; otherwise use Open Video in the GUI")
    ap.add_argument("--define-roi", action="store_true", help="draw lane regions with the mouse")
    ap.add_argument("--headless", type=int, metavar="N", help="run N frames without GUI")
    a = ap.parse_args()
    if not a.video and (a.define_roi or a.headless):
        ap.error("--define-roi and --headless need a video file")
    if a.define_roi:
        define_roi(a.video)
    elif a.headless:
        run_headless(a.video, a.headless)
    else:
        run_gui(a.video)
