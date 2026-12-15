import numpy as np

# Input & Output Paths
VIDEO_PATH = "data/store.mp4"
OUTPUT_VIDEO_PATH = "outputs/demo_output.mp4"
HEATMAP_PATH = "outputs/store_heatmap.jpg"
REPORT_CSV_PATH = "outputs/store_report.csv"
CHART_PATH = "outputs/dwell_time_chart.png"

# Model & Tracking Settings
MODEL_PATH = "yolo11n.pt"
TRACKER_CONFIG = "bytetrack.yaml"
TARGET_CLASS_ID = 0  # 0 = person in COCO dataset

# Crowding Alert Threshold (maximum comfortable people in a zone before alert)
CROWD_THRESHOLDS = {
    "Area 1 (A1)": 4,
    "Area 2 (A2)": 3,
    "Area 3 (A3)": 4,
    "Register": 3,
    "Entrance": 4,
}

# Reference resolution used when defining coordinates
REF_WIDTH = 1280.0
REF_HEIGHT = 720.0

# Store Floor Zones (Polygon coordinates & label positions)
ZONES_CONFIG = [
    {
        "name": "Area 1 (A1)",
        "short": "A1",
        "poly": np.array([[615, 115], [1165, 235], [1025, 495], [535, 295]]),
        "label_pos": (875, 225),
    },
    {
        "name": "Area 2 (A2)",
        "short": "A2",
        "poly": np.array([[285, 85], [615, 115], [535, 295], [235, 185]]),
        "label_pos": (300, 75),
    },
    {
        "name": "Area 3 (A3)",
        "short": "A3",
        "poly": np.array([[235, 185], [535, 295], [785, 435], [465, 650]]),
        "label_pos": (455, 360),
    },
    {
        "name": "Register",
        "short": "Register",
        "poly": np.array([[30, 155], [235, 185], [325, 520], [115, 510]]),
        "label_pos": (20, 210),
    },
    {
        "name": "Entrance",
        "short": "Entrance",
        "poly": np.array([[785, 435], [1065, 515], [965, 710], [685, 650]]),
        "label_pos": (1010, 625),
    },
]