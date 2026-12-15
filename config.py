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

ZONES_CONFIG = [
    {
        "name": "Area 1 (A1)",
        "short": "A1",
        "poly": np.array([[398, 597], [119, 105], [350, 63], [798, 361], [402, 596]]),
        "label_pos": (413, 344),
    },
    {
        "name": "Area 2 (A2)",
        "short": "A2",
        "poly": np.array([[81, 43], [121, 103], [503, 18], [457, 9], [85, 40]]),
        "label_pos": (249, 42),
    },
    {
        "name": "Area 3 (A3)",
        "short": "A3",
        "poly": np.array([[354, 58], [568, 16], [986, 235], [798, 357]]),
        "label_pos": (676, 166),
    },
    {
        "name": "Register",
        "short": "Register",
        "poly": np.array([[7, 200], [153, 167], [350, 518], [134, 611], [8, 203]]),
        "label_pos": (130, 339),
    },
    {
        "name": "Entrance",
        "short": "Entrance",
        "poly": np.array([[947, 456], [689, 644], [834, 710], [1061, 557], [951, 456]]),
        "label_pos": (896, 564),
    },
]