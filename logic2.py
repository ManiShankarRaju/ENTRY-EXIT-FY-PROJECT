import cv2
import time
import numpy as np
from collections import defaultdict, deque
from ultralytics import YOLO

# =========================================================
# CONFIG
# =========================================================
VIDEO_SOURCE = "walk1.mp4"
MODEL_WEIGHTS = "yolov8n.pt"
TRACKER_TYPE = "botsort.yaml"

CONF_THRESHOLD = 0.3
IOU_THRESHOLD = 0.5
COOLDOWN_TIME = 1.0
MAX_HISTORY = 30

# =========================================================
# REGION DRAWING
# =========================================================
region_points = []
drawing_done = False

def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(region_points) < 4:
        region_points.append((x, y))
        print(f"Point {len(region_points)}: {x},{y}")

def setup_inside_region(frame):
    global region_points, drawing_done
    region_points = []
    drawing_done = False

    cv2.namedWindow("Draw Region")
    cv2.setMouseCallback("Draw Region", mouse_callback)

    while not drawing_done:
        temp = frame.copy()

        for p in region_points:
            cv2.circle(temp, p, 5, (255, 0, 0), -1)

        if len(region_points) >= 2:
            cv2.polylines(temp, [np.array(region_points)], False, (255, 255, 0), 2)

        cv2.imshow("Draw Region", temp)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('c') and len(region_points) == 4:
            drawing_done = True
        elif key == ord('r'):
            region_points = []

    cv2.destroyWindow("Draw Region")
    return np.array(region_points, np.int32)

# =========================================================
# HELPERS
# =========================================================
def feet_point(box):
    x, y, w, h = box
    return int(x), int(y + h / 2)

def point_in_region(pt, region):
    return cv2.pointPolygonTest(region, pt, False) >= 0

# =========================================================
# MAIN
# =========================================================
def main():
    model = YOLO(MODEL_WEIGHTS)
    cap = cv2.VideoCapture(VIDEO_SOURCE)

    ret, first_frame = cap.read()
    INSIDE_REGION = setup_inside_region(first_frame)

    prev_inside = {}
    track_history = defaultdict(lambda: deque(maxlen=MAX_HISTORY))
    cooldown = {}

    inside_ids = set()
    counts = {"entry": 0, "exit": 0}

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(
            frame,
            persist=True,
            tracker=TRACKER_TYPE,
            conf=CONF_THRESHOLD,
            iou=IOU_THRESHOLD,
            classes=[0],
            verbose=False
        )

        current_ids = set()

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xywh.cpu().numpy()
            ids = results[0].boxes.id.int().cpu().tolist()
            current_ids = set(ids)

            for box, tid in zip(boxes, ids):
                foot = feet_point(box)
                inside_now = point_in_region(foot, INSIDE_REGION)
                prev_state = prev_inside.get(tid, False)
                now = time.time()

                # ENTRY (only if not already inside)
                if inside_now and tid not in inside_ids:
                    if now - cooldown.get(tid, 0) > COOLDOWN_TIME:
                        inside_ids.add(tid)
                        counts["entry"] += 1
                        cooldown[tid] = now
                        print(f"[ENTRY] ID {tid} | Entry={counts['entry']}")

                # EXIT (only if ID was actually inside)
                if not inside_now and tid in inside_ids:
                    if now - cooldown.get(tid, 0) > COOLDOWN_TIME:
                        inside_ids.remove(tid)
                        counts["exit"] += 1
                        cooldown[tid] = now
                        print(f"[EXIT] ID {tid} | Exit={counts['exit']}")

                prev_inside[tid] = inside_now

                # DRAW
                x, y, w, h = box
                x1, y1 = int(x - w / 2), int(y - h / 2)
                x2, y2 = int(x + w / 2), int(y + h / 2)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.circle(frame, foot, 4, (255, 0, 0), -1)
                cv2.putText(frame, f"ID {tid}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        # CLEAN LOST IDS (NO EXIT COUNT HERE)
        for tid in list(inside_ids):
            if tid not in current_ids:
                inside_ids.remove(tid)

        occupancy = len(inside_ids)

        cv2.polylines(frame, [INSIDE_REGION], True, (255, 255, 0), 2)
        cv2.putText(frame, f"Entry: {counts['entry']}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"Exit: {counts['exit']}", (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(frame, f"Occupancy: {occupancy}", (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow("People Counter", frame)
        if cv2.waitKey(1) & 0xFF in [27, ord('q')]:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
