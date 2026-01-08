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
# GLOBALS FOR REGION DRAWING
# =========================================================
region_points = []
drawing_done = False
temp_frame = None

# =========================================================
# MOUSE CALLBACK
# =========================================================
def mouse_callback(event, x, y, flags, param):
    global region_points, temp_frame
    if event == cv2.EVENT_LBUTTONDOWN and len(region_points) < 4:
        region_points.append((x, y))
        print(f"Point {len(region_points)}: ({x}, {y})")

# =========================================================
# DRAW INSIDE REGION INTERACTIVELY
# =========================================================
def setup_inside_region(frame):
    global region_points, drawing_done, temp_frame

    region_points = []
    drawing_done = False

    cv2.namedWindow("Draw INSIDE Region")
    cv2.setMouseCallback("Draw INSIDE Region", mouse_callback)

    print("\nDRAW INSIDE REGION")
    print("Click 4 points INSIDE the room (feet area)")
    print("Order: Top-Left → Top-Right → Bottom-Right → Bottom-Left")
    print("Press 'c' to confirm | 'r' to reset\n")

    while not drawing_done:
        temp_frame = frame.copy()

        # Draw points
        for p in region_points:
            cv2.circle(temp_frame, p, 6, (255, 0, 0), -1)

        # Draw polygon preview
        if len(region_points) >= 2:
            cv2.polylines(
                temp_frame,
                [np.array(region_points, np.int32)],
                False,
                (255, 255, 0),
                2
            )

        cv2.putText(
            temp_frame,
            f"Points: {len(region_points)}/4",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow("Draw INSIDE Region", temp_frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('c') and len(region_points) == 4:
            drawing_done = True
        elif key == ord('r'):
            region_points = []
            print("Reset region. Draw again.")

    cv2.destroyWindow("Draw INSIDE Region")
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

    if not cap.isOpened():
        print("ERROR: Cannot open video")
        return

    # Get first frame for region setup
    ret, first_frame = cap.read()
    if not ret:
        print("ERROR: Cannot read first frame")
        return

    INSIDE_REGION = setup_inside_region(first_frame)

    track_history = defaultdict(lambda: deque(maxlen=MAX_HISTORY))
    prev_inside = {}
    cooldown = {}
    counted_entry = {}

    counts = {"entry": 0, "exit": 0, "occupancy": 0}

    while True:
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

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xywh.cpu().numpy()
            ids = results[0].boxes.id.int().cpu().tolist()

            for box, tid in zip(boxes, ids):
                foot = feet_point(box)
                track_history[tid].append(foot)

                inside_now = point_in_region(foot, INSIDE_REGION)
                prev_state = prev_inside.get(tid, inside_now)
                now = time.time()

                # ENTRY: count only once per ID until they exit
                if not prev_state and inside_now:
                    if tid not in counted_entry or not counted_entry[tid]:
                        if tid not in cooldown or now - cooldown.get(tid, 0) > COOLDOWN_TIME:
                            counts["entry"] += 1
                            counts["occupancy"] += 1
                            counted_entry[tid] = True
                            cooldown[tid] = now
                            print(f"[ENTRY] ID {tid}")

                # EXIT: when leaving, decrement occupancy
                if prev_state and not inside_now:
                    if tid not in cooldown or now - cooldown.get(tid, 0) > COOLDOWN_TIME:
                        counts["exit"] += 1
                        counts["occupancy"] = max(0, counts["occupancy"] - 1)
                        counted_entry[tid] = False  # reset for next entry
                        cooldown[tid] = now
                        print(f"[EXIT] ID {tid}")

                prev_inside[tid] = inside_now

                # DRAW BOX
                x, y, w, h = box
                x1, y1 = int(x - w / 2), int(y - h / 2)
                x2, y2 = int(x + w / 2), int(y + h / 2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(frame, f"ID {tid}", (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

                # DRAW TRAIL
                pts = np.array(track_history[tid], np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], False, (0, 255, 255), 2)

                # DRAW FEET
                cv2.circle(frame, foot, 4, (255, 0, 0), -1)

        # UI
        cv2.polylines(frame, [INSIDE_REGION], True, (255, 255, 0), 2)
        cv2.rectangle(frame, (10, 10), (350, 150), (0, 0, 0), -1)
        cv2.putText(frame, f"Entry: {counts['entry']}", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"Exit: {counts['exit']}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(frame, f"Occupancy: {counts['occupancy']}", (20, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow("People Counter", frame)
        if cv2.waitKey(1) & 0xFF in [27, ord('q')]:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
