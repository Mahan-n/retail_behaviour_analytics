# Intelligent Retail Behavior Analytics

A computer vision pipeline built with **YOLOv11**, **ByteTrack**, and **Supervision** to analyze customer movement, zone dwell times, crowding bottlenecks, and spatial foot-traffic density in retail environments.

---

## Key Features

- **Multi-Object Person Tracking:** Detects and tracks individual shoppers across frames using **YOLOv11** (`yolo11n`) paired with **ByteTrack** persistent ID assignment.
- **Interactive Polygon Zone Calibration (`--calibrate`):** Built-in mouse-click calibration tool to map custom store floor zones (`Entrance`, `Register`, `Area 1`, `Area 2`, `Area 3`) with automatic resolution scaling.
- **Real-Time Dwell-Time Analytics:** Calculates per-shopper time spent inside each store zone using bottom-center foot-position anchors.
- **Automated Crowding Alerts:** Monitors live zone headcount against configurable capacity thresholds in `config.py`, highlighting congested areas in red and triggering a live warning banner.
- **Spatial Heatmap & Quantitative Reporting:** Automatically exports a Gaussian-smoothed foot-traffic heatmap (`outputs/store_heatmap.jpg`), a zone summary spreadsheet (`outputs/store_report.csv`), and an engagement bar chart (`outputs/dwell_time_chart.png`).

---

## Analytics Outputs

### Spatial Foot-Traffic Heatmap
![Store Traffic Heatmap](outputs/store_heatmap.jpg)

### Average Dwell Time by Store Zone
![Dwell Time Chart](outputs/dwell_time_chart.png)

---

## Project Structure

```text
retail_behaviour_analytics/
├── config.py                  # Store zone polygons, crowding thresholds, and file paths
├── main.py                    # Core tracking, calibration, alert, and reporting pipeline
├── requirements.txt           # Python dependencies
├── .gitignore                 # Excludes virtual environments, model weights, and large videos
├── data/
│   └── store.mp4              # Input retail surveillance footage (not tracked in Git)
└── outputs/
    ├── store_heatmap.jpg      # Generated foot-traffic density overlay
    ├── dwell_time_chart.png   # Zone dwell-time comparison chart
    ├── store_report.csv       # Quantitative zone performance report
    └── demo_output.mp4        # Annotated output video (generated locally)