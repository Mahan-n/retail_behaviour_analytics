import os
import sys
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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


def initialize_zones(width: int, height: int, custom_thresholds: dict = None):
    """Scale polygon coordinates from config.py to match the input video resolution."""
    scale_x = width / config.REF_WIDTH
    scale_y = height / config.REF_HEIGHT
    thresholds = custom_thresholds if custom_thresholds is not None else config.CROWD_THRESHOLDS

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
            "threshold": thresholds.get(z["name"], 4),
            "dwell_frames": defaultdict(int),
            "alert_frames": 0,
        })
    return zones


def save_heatmap(background_frame: np.ndarray, heatmap_grid: np.ndarray):
    """Blend Gaussian-smoothed customer foot-traffic density onto the store layout."""
    heatmap_blur = cv2.GaussianBlur(heatmap_grid, (61, 61), 0)
    heatmap_norm = cv2.normalize(heatmap_blur, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)
    blended = cv2.addWeighted(background_frame, 0.58, heatmap_color, 0.42, 0)
    cv2.imwrite(config.HEATMAP_PATH, blended)


def save_reports(zones: list, fps: float):
    """Export zone engagement metrics to CSV and generate a summary dwell-time bar chart."""
    rows = []
    for z in zones:
        dwell_seconds = [frames / fps for frames in z["dwell_frames"].values()]
        unique_visitors = len(dwell_seconds)
        total_dwell = round(sum(dwell_seconds), 2)
        avg_dwell = round(float(np.mean(dwell_seconds)), 2) if dwell_seconds else 0.0
        max_dwell = round(float(np.max(dwell_seconds)), 2) if dwell_seconds else 0.0
        alert_duration_sec = round(z["alert_frames"] / fps, 2)

        rows.append({
            "Zone": z["name"],
            "Unique_Visitors": unique_visitors,
            "Total_Dwell_Sec": total_dwell,
            "Avg_Dwell_Sec": avg_dwell,
            "Max_Dwell_Sec": max_dwell,
            "Crowd_Alert_Sec": alert_duration_sec,
        })

    df = pd.DataFrame(rows)
    df.to_csv(config.REPORT_CSV_PATH, index=False)

    plt.figure(figsize=(8, 4.5))
    bars = plt.bar(df["Zone"], df["Avg_Dwell_Sec"], color=["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"])
    plt.title("Average Customer Dwell Time by Store Zone", fontsize=13, fontweight="bold")
    plt.xlabel("Store Zone", fontsize=11)
    plt.ylabel("Average Dwell Time (Seconds)", fontsize=11)
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2.0, height + 0.15, f"{height:.1f}s", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(config.CHART_PATH, dpi=150)
    plt.close()
    return df


def run_analytics(
    video_path: str = None,
    show_window: bool = True,
    custom_thresholds: dict = None,
    progress_callback=None,
):
    """Run full detection, tracking, dwell-time, FPS benchmarking, and report generation."""
    target_video = video_path or config.VIDEO_PATH
    os.makedirs(os.path.dirname(config.OUTPUT_VIDEO_PATH), exist_ok=True)

    model = YOLO(config.MODEL_PATH)
    cap = cv2.VideoCapture(target_video)

    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file at {target_video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(config.OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))

    zones = initialize_zones(width, height, custom_thresholds=custom_thresholds)
    heatmap_grid = np.zeros((height, width), dtype=np.float32)
    first_frame = None

    frame_idx = 0
    unique_ids = set()
    fps_samples = []
    start_time = time.perf_counter()

    while cap.isOpened():
        frame_start = time.perf_counter()
        success, frame = cap.read()
        if not success:
            break

        frame_idx += 1
        if first_frame is None:
            first_frame = frame.copy()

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
                z["alert_frames"] += 1
                crowded_zones.append(f"{z['name']} ({current_count}/{z['threshold']})")

            border_color = (0, 0, 255) if is_crowded else (220, 40, 20)
            cv2.polylines(frame, [z["poly"]], isClosed=True, color=border_color, thickness=3)

            zone_title = f"{z['name']} [{current_count}]"
            draw_outlined_text(frame, zone_title, z["label_pos"], font_scale=0.7)

        # 3. Draw person boxes, accumulate heatmap, and update per-person dwell timers
        if detections.tracker_id is not None:
            for idx, (tracker_id, box) in enumerate(zip(detections.tracker_id, detections.xyxy)):
                unique_ids.add(int(tracker_id))
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (140, 90, 210), 2)

                foot_x = int((x1 + x2) / 2)
                foot_y = int(y2)
                cv2.circle(heatmap_grid, (foot_x, foot_y), radius=24, color=1, thickness=-1)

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

        # 4. Calculate real-time processing FPS and draw telemetry overlay
        frame_elapsed = max(time.perf_counter() - frame_start, 1e-6)
        inst_fps = 1.0 / frame_elapsed
        fps_samples.append(inst_fps)

        if crowded_zones:
            alert_text = "CROWD ALERT: " + " | ".join(crowded_zones)
            cv2.rectangle(frame, (15, 12), (width - 15, 52), (0, 0, 200), -1)
            cv2.putText(frame, alert_text, (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
            telemetry_y = 80
        else:
            telemetry_y = 35

        telemetry_text = f"FPS: {inst_fps:.1f} | Tracked Visitors: {len(unique_ids)}"
        draw_outlined_text(frame, telemetry_text, (20, telemetry_y), font_scale=0.65, text_color=(0, 255, 180))

        video_writer.write(frame)

        if progress_callback is not None:
            progress_callback(min(frame_idx / total_frames, 1.0), frame_idx, total_frames, inst_fps)

        if show_window:
            cv2.imshow("Retail Behavior Analytics", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    total_elapsed = round(time.perf_counter() - start_time, 2)
    avg_fps = round(float(np.mean(fps_samples)), 2) if fps_samples else 0.0

    cap.release()
    video_writer.release()
    if show_window:
        cv2.destroyAllWindows()

    # 5. Generate spatial heatmap, CSV summary, bar chart, and system performance benchmark
    if first_frame is not None:
        save_heatmap(first_frame, heatmap_grid)
    zone_df = save_reports(zones, fps)

    perf_metrics = {
        "Model": config.MODEL_PATH,
        "Tracker": config.TRACKER_CONFIG,
        "Resolution": f"{width}x{height}",
        "Frames_Processed": frame_idx,
        "Total_Time_Sec": total_elapsed,
        "Average_FPS": avg_fps,
        "Total_Unique_Visitors": len(unique_ids),
    }
    perf_path = os.path.join(os.path.dirname(config.REPORT_CSV_PATH), "performance_metrics.csv")
    pd.DataFrame([perf_metrics]).to_csv(perf_path, index=False)

    print("Analytics pipeline complete! Generated outputs:")
    print(f" - Demo Video:  {config.OUTPUT_VIDEO_PATH}")
    print(f" - Heatmap:     {config.HEATMAP_PATH}")
    print(f" - Zone Report: {config.REPORT_CSV_PATH}")
    print(f" - Chart:       {config.CHART_PATH}")
    print(f" - Performance: {perf_path} (Avg FPS: {avg_fps})")

    return zone_df, perf_metrics


if __name__ == "__main__":
    if "--calibrate" in sys.argv:
        calibrate_zones()
    else:
        run_analytics()