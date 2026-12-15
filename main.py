import os
import sys
import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO
from collections import defaultdict
import config


def draw_outlined_text(img, text, pos, font_scale=0.65, text_color=(255, 255, 255), border_color=(0, 0, 0), thickness=2):
    """Draw readable text with a contrasting outline."""
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, font_scale, border_color, thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, thickness, cv2.LINE_AA)


def calibrate_zones():
    """Interactive tool to click exact polygon corners on the first frame and print config coordinates."""
    cap = cv2.VideoCapture(config.VIDEO_PATH)
    success, frame = cap.read()
    cap.release()

    if not success:
        raise FileNotFoundError(f"Could not read video at {config.VIDEO_PATH}")

    height, width = frame.shape[:2]
    scale_x = config.REF_WIDTH / width
    scale_y = config.REF_HEIGHT / height

    zone_names = [
        ("Area 1 (A1)", "A1"),
        ("Area 2 (A2)", "A2"),
        ("Area 3 (A3)", "A3"),
        ("Register", "Register"),
        ("Entrance", "Entrance"),
    ]

    current_idx = 0
    current_points = []
    completed_zones = []

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and current_idx < len(zone_names):
            current_points.append((x, y))

    window_name = "Zone Calibration - Left Click: Add Corner | ENTER: Save Zone | R: Reset Zone | Q: Finish"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    while True:
        display = frame.copy()

        for z in completed_zones:
            pts = np.array(z["raw_poly"], dtype=np.int32)
            cv2.polylines(display, [pts], isClosed=True, color=(0, 220, 0), thickness=2)
            draw_outlined_text(display, z["name"], z["raw_label"], font_scale=0.65, text_color=(0, 255, 0))

        if current_idx < len(zone_names):
            active_name = zone_names[current_idx][0]
            draw_outlined_text(display, f"Drawing: {active_name} (Click corners -> Press ENTER)", (20, 35), font_scale=0.7, text_color=(0, 255, 255))

            for pt in current_points:
                cv2.circle(display, pt, 5, (0, 0, 255), -1)
            if len(current_points) > 1:
                cv2.polylines(display, [np.array(current_points, dtype=np.int32)], isClosed=False, color=(255, 100, 0), thickness=2)
        else:
            draw_outlined_text(display, "All 5 zones captured! Press Q to print config.py code.", (20, 35), font_scale=0.7, text_color=(0, 255, 0))

        cv2.imshow(window_name, display)
        key = cv2.waitKey(20) & 0xFF

        if key == 13 and len(current_points) >= 3 and current_idx < len(zone_names):
            name, short = zone_names[current_idx]
            scaled_poly = [[int(px * scale_x), int(py * scale_y)] for px, py in current_points]
            cx = int(sum(p[0] for p in current_points) / len(current_points))
            cy = int(sum(p[1] for p in current_points) / len(current_points))
            scaled_label = (int(cx * scale_x), int(cy * scale_y))

            completed_zones.append({
                "name": name,
                "short": short,
                "raw_poly": list(current_points),
                "raw_label": (cx, cy),
                "scaled_poly": scaled_poly,
                "scaled_label": scaled_label,
            })
            current_points = []
            current_idx += 1

        elif key == ord("r"):
            current_points = []

        elif key == ord("q"):
            break

    cv2.destroyAllWindows()

    if completed_zones:
        print("\n=== COPY THIS INTO config.py (Replace ZONES_CONFIG) ===\n")
        print("ZONES_CONFIG = [")
        for z in completed_zones:
            print("    {")
            print(f'        "name": "{z["name"]}",')
            print(f'        "short": "{z["short"]}",')
            print(f'        "poly": np.array({z["scaled_poly"]}),')
            print(f'        "label_pos": {z["scaled_label"]},')
            print("    },")
        print("]\n======================================================\n")


def initialize_zones(width: int, height: int):
    """Scale polygon coordinates from config.py to match the input video resolution."""
    scale_x = width / config.REF_WIDTH
    scale_y = height / config.REF_HEIGHT

    zones = []
    for z in config.ZONES_CONFIG:
        scaled_poly = (z["poly"] * [scale_x, scale_y]).astype(int)
        scaled_label = (int(z["label_pos"][0] * scale_x), int(z["label_pos"][1] * scale_y))
        zone_obj = sv.PolygonZone(polygon=scaled_poly, triggering_anchors=[sv.Position.BOTTOM_CENTER])

        zones.append({
            "name": z["name"],
            "short": z["short"],
            "poly": scaled_poly,
            "label_pos": scaled_label,
            "zone": zone_obj,
            "threshold": config.CROWD_THRESHOLDS.get(z["name"], 4),
            "dwell_frames": defaultdict(int),
        })
    return zones


def run_analytics():
    os.makedirs(os.path.dirname(config.OUTPUT_VIDEO_PATH), exist_ok=True)

    model = YOLO(config.MODEL_PATH)
    cap = cv2.VideoCapture(config.VIDEO_PATH)

    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file at {config.VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(config.OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))

    zones = initialize_zones(width, height)

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # 1. Detect and track people
        results = model.track(
            frame,
            persist=True,
            classes=[config.TARGET_CLASS_ID],
            tracker=config.TRACKER_CONFIG,
            verbose=False,
        )[0]
        detections = sv.Detections.from_ultralytics(results)

        # 2. Trigger zone occupancy and check crowding thresholds
        zone_masks = [z["zone"].trigger(detections=detections) for z in zones]
        crowded_zones = []

        for z in zones:
            current_count = z["zone"].current_count
            is_crowded = current_count >= z["threshold"]
            if is_crowded:
                crowded_zones.append(f"{z['name']} ({current_count}/{z['threshold']})")

            # Turn zone border red on crowding alert; otherwise keep blue
            border_color = (0, 0, 255) if is_crowded else (220, 40, 20)
            cv2.polylines(frame, [z["poly"]], isClosed=True, color=border_color, thickness=3)

            zone_title = f"{z['name']} [{current_count}]"
            draw_outlined_text(frame, zone_title, z["label_pos"], font_scale=0.7)

        # 3. Draw person boxes and per-person dwell timers
        if detections.tracker_id is not None:
            for idx, (tracker_id, box) in enumerate(zip(detections.tracker_id, detections.xyxy)):
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (140, 90, 210), 2)

                active_label = None
                for z_idx, z in enumerate(zones):
                    if zone_masks[z_idx][idx]:
                        z["dwell_frames"][tracker_id] += 1
                        seconds_spent = z["dwell_frames"][tracker_id] / fps
                        active_label = f"{z['short']}: {seconds_spent:.1f} sec"
                        break

                if active_label:
                    draw_outlined_text(
                        frame,
                        active_label,
                        (x1, max(20, y1 - 8)),
                        font_scale=0.55,
                        text_color=(120, 60, 230),
                        border_color=(255, 255, 255),
                        thickness=2,
                    )

        # 4. Display top alert banner if any zone is congested
        if crowded_zones:
            alert_text = "CROWD ALERT: " + " | ".join(crowded_zones)
            cv2.rectangle(frame, (15, 12), (width - 15, 52), (0, 0, 200), -1)
            cv2.putText(frame, alert_text, (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

        # Save processed frame to output video and display
        video_writer.write(frame)
        cv2.imshow("Retail Behavior Analytics", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    video_writer.release()
    cv2.destroyAllWindows()
    print(f"Annotated demo video saved to: {config.OUTPUT_VIDEO_PATH}")


if __name__ == "__main__":
    if "--calibrate" in sys.argv:
        calibrate_zones()
    else:
        run_analytics()