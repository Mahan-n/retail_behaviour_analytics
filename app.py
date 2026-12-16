import os
import tempfile
import pandas as pd
import streamlit as st
import config
from main import run_analytics

st.set_page_config(
    page_title="Retail Behavior Analytics Dashboard",
    page_icon="📊",
    layout="wide",
)

st.title("Retail Behavior Analytics Dashboard")
st.caption("YOLOv11 + ByteTrack Real-Time Customer Tracking, Dwell-Time & Crowd Monitoring")

# --- Sidebar: Video Input & Zone Crowd Thresholds ---
st.sidebar.header("Configuration")

video_source = st.sidebar.radio(
    "Select Video Source",
    options=["Default Store Video (data/store.mp4)", "Upload Custom Video (.mp4)"],
)

uploaded_file = None
if video_source == "Upload Custom Video (.mp4)":
    uploaded_file = st.sidebar.file_uploader("Upload surveillance footage", type=["mp4", "avi", "mov"])

st.sidebar.subheader("Zone Crowding Thresholds")
custom_thresholds = {}
for zone_name, default_val in config.CROWD_THRESHOLDS.items():
    custom_thresholds[zone_name] = st.sidebar.number_input(
        f"{zone_name} Max Capacity",
        min_value=1,
        max_value=50,
        value=int(default_val),
        step=1,
    )

run_button = st.sidebar.button("Run Analytics Pipeline", type="primary", use_container_width=True)

# --- Execution Pipeline ---
if run_button:
    target_path = config.VIDEO_PATH
    temp_path = None

    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(uploaded_file.read())
            temp_path = tmp.name
            target_path = temp_path

    if not os.path.exists(target_path):
        st.error(f"Video file not found at `{target_path}`. Please upload a video or check `config.py`.")
    else:
        progress_bar = st.progress(0.0, text="Initializing YOLOv11 & ByteTrack...")
        status_text = st.empty()

        def update_progress(ratio, frame_idx, total_frames, inst_fps):
            progress_bar.progress(ratio, text=f"Processing frame {frame_idx}/{total_frames} — Speed: {inst_fps:.1f} FPS")

        try:
            with st.spinner("Running detection, tracking, and spatial analytics..."):
                run_analytics(
                    video_path=target_path,
                    show_window=False,
                    custom_thresholds=custom_thresholds,
                    progress_callback=update_progress,
                )
            progress_bar.empty()
            status_text.success("Analytics pipeline completed successfully!")
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

# --- Results & Visualization Tabs ---
perf_path = os.path.join(os.path.dirname(config.REPORT_CSV_PATH), "performance_metrics.csv")

if os.path.exists(config.REPORT_CSV_PATH) and os.path.exists(perf_path):
    zone_df = pd.read_csv(config.REPORT_CSV_PATH)
    perf_df = pd.read_csv(perf_path)
    perf = perf_df.iloc[0]

    # Top KPI Metrics Row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Average Speed (FPS)", f"{perf['Average_FPS']} FPS")
    col2.metric("Unique Visitors", int(perf["Total_Unique_Visitors"]))
    col3.metric("Frames Processed", int(perf["Frames_Processed"]))
    col4.metric("Busiest Zone", zone_df.sort_values("Unique_Visitors", ascending=False).iloc[0]["Zone"])

    st.divider()

    tab_visuals, tab_reports, tab_perf = st.tabs(["Heatmaps & Charts", "Zone Analytics & Downloads", "System Benchmark"])

    with tab_visuals:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Spatial Foot-Traffic Heatmap")
            if os.path.exists(config.HEATMAP_PATH):
                st.image(config.HEATMAP_PATH, use_container_width=True)
        with c2:
            st.subheader("Average Dwell Time by Zone")
            if os.path.exists(config.CHART_PATH):
                st.image(config.CHART_PATH, use_container_width=True)

    with tab_reports:
        st.subheader("Zone Engagement Summary")
        st.dataframe(zone_df, use_container_width=True, hide_index=True)

        dl1, dl2, dl3 = st.columns(3)
        with dl1:
            st.download_button(
                "Download Zone Report (CSV)",
                data=zone_df.to_csv(index=False).encode("utf-8"),
                file_name="store_report.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with dl2:
            if os.path.exists(config.HEATMAP_PATH):
                with open(config.HEATMAP_PATH, "rb") as f:
                    st.download_button(
                        "Download Heatmap (JPG)",
                        data=f.read(),
                        file_name="store_heatmap.jpg",
                        mime="image/jpeg",
                        use_container_width=True,
                    )
        with dl3:
            if os.path.exists(config.OUTPUT_VIDEO_PATH):
                with open(config.OUTPUT_VIDEO_PATH, "rb") as f:
                    st.download_button(
                        "Download Annotated Video (MP4)",
                        data=f.read(),
                        file_name="demo_output.mp4",
                        mime="video/mp4",
                        use_container_width=True,
                    )

    with tab_perf:
        st.subheader("Model & Hardware Benchmark")
        st.dataframe(perf_df, use_container_width=True, hide_index=True)
else:
    st.info("Click **Run Analytics Pipeline** in the sidebar to process a video and view analytics.")