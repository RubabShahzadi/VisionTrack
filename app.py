
import os
import time
import tempfile
from pathlib import Path

import streamlit as st

from src.video_processor import process_video


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SILINEXA | AI Vision",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "processed_video" not in st.session_state:
    st.session_state.processed_video = None

if "processing_stats" not in st.session_state:
    st.session_state.processing_stats = {}

if "selected_page" not in st.session_state:
    st.session_state.selected_page = "Dashboard"


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #e5e7eb;
}

section[data-testid="stSidebar"] {
    background-color: #111827;
}

.hero {
    padding: 28px;
    border-radius: 15px;
    background: linear-gradient(120deg, #111827, #172554);
    border: 1px solid #263b63;
    margin-bottom: 25px;
}

.hero h1 {
    color: #60a5fa;
    font-size: 38px;
    margin-bottom: 8px;
}

.hero p {
    color: #cbd5e1;
    font-size: 16px;
}

.status-card {
    background: #111827;
    border: 1px solid #263449;
    padding: 20px;
    border-radius: 12px;
    margin-bottom: 15px;
}

.status-card h3 {
    color: #60a5fa;
    margin-bottom: 8px;
}

.metric-card {
    background: #111827;
    border: 1px solid #263449;
    padding: 18px;
    border-radius: 12px;
}

div.stButton > button {
    border-radius: 8px;
    font-weight: 600;
}

h1, h2, h3 {
    color: #f8fafc;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def display_processed_video(video_path):

    if not video_path or not os.path.exists(video_path):
        st.info("No processed video available yet.")
        return

    with open(video_path, "rb") as video_file:
        video_bytes = video_file.read()

    st.video(video_bytes)

    st.download_button(
        label="⬇️ Download Processed Video",
        data=video_bytes,
        file_name="SILINEXA_Tracked_Video.mp4",
        mime="video/mp4",
        use_container_width=True
    )


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.markdown("# 🎯 SILINEXA")
    st.caption("INTELLIGENT COMPUTER VISION")

    st.markdown("---")

    selected_page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Video Tracking",
            "Analytics",
            "About Project"
        ],
        key="selected_page"
    )

    st.markdown("---")

    st.markdown("### SYSTEM STATUS")

    st.success("AI Engine Ready")
    st.info("YOLO + ByteTrack Connected")

    st.markdown("---")

    st.caption("SILINEXA AI Research Project")


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if selected_page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>🎯 SILINEXA AI Vision</h1>
        <p>
            Intelligent Object Detection, Multi-Object Tracking
            and Computer Vision Analytics.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("System Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="status-card">
            <h3>YOLO11n</h3>
            <p>Real-time Object Detection</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="status-card">
            <h3>ByteTrack</h3>
            <p>Multi-Object Tracking</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="status-card">
            <h3>Computer Vision</h3>
            <p>Visual Tracking Analytics</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Latest processed video

    st.subheader("🎬 Latest Processed Video")

    video_path = st.session_state.processed_video

    if video_path and os.path.exists(video_path):

        display_processed_video(video_path)

        stats = st.session_state.processing_stats

        if stats:

            st.markdown("### Processing Summary")

            metric1, metric2 = st.columns(2)

            with metric1:
                st.metric(
                    "Unique Objects",
                    stats.get("unique_objects", 0)
                )

            with metric2:
                st.metric(
                    "Processing Time",
                    f"{stats.get('processing_time', 0):.2f} sec"
                )

    else:

        st.info(
            "No processed video available. "
            "Go to Video Tracking and upload a video to get started."
        )

    st.markdown("---")

    # Core capabilities

    st.subheader("Core Capabilities")

    cap1, cap2, cap3 = st.columns(3)

    with cap1:
        st.markdown("**🎯 Object Detection**")
        st.caption("Detect objects in video frames using YOLO.")

    with cap2:
        st.markdown("**🔗 Multi-Object Tracking**")
        st.caption("Track individual objects using ByteTrack.")

    with cap3:
        st.markdown("**📊 Tracking Analytics**")
        st.caption("Visualize trajectories and tracking statistics.")


# --------------------------------------------------
# VIDEO TRACKING
# --------------------------------------------------

elif selected_page == "Video Tracking":

    st.title("🎥 Video Object Tracking")

    st.write(
        "Upload a video to detect and track multiple objects."
    )

    uploaded_file = st.file_uploader(
        "Upload Video",
        type=["mp4", "avi", "mov", "mkv"],
        help="Upload a video for AI-powered object tracking."
    )

    col1, col2 = st.columns(2)

    with col1:
        confidence = st.slider(
            "Detection Confidence",
            min_value=0.10,
            max_value=0.90,
            value=0.35,
            step=0.05
        )

    with col2:
        image_size = st.selectbox(
            "Image Size",
            [320, 480, 640, 800],
            index=2
        )

    model_path = st.selectbox(
        "YOLO Model",
        ["yolo11n.pt"]
    )

    if uploaded_file is not None:

        st.success(f"Uploaded: {uploaded_file.name}")

        if st.button(
            "🚀 Start Video Tracking",
            use_container_width=True
        ):

            temp_input = None

            try:

                output_dir = Path("data/output")
                output_dir.mkdir(
                    parents=True,
                    exist_ok=True
                )

                output_path = str(
                    output_dir / "web_app_output.mp4"
                )

                # Save uploaded video temporarily

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=Path(uploaded_file.name).suffix
                ) as temp_file:

                    temp_file.write(
                        uploaded_file.getbuffer()
                    )

                    temp_input = temp_file.name

                # Process video

                with st.spinner(
                    "SILINEXA AI is processing your video..."
                ):

                    processing_stats = process_video(
                        input_path=temp_input,
                        output_path=output_path,
                        model_path=model_path,
                        confidence=confidence,
                        image_size=image_size
                    )

                # Save results in session state

                st.session_state.processed_video = output_path

                st.session_state.processing_stats = processing_stats

                st.success(
                    "Video processing completed successfully!"
                )

                st.rerun()

            except Exception as error:

                st.error(
                    f"Processing Error: {error}"
                )

            finally:

                if temp_input and os.path.exists(temp_input):
                    os.remove(temp_input)

    st.markdown("---")

    st.subheader("🎬 Processed Video")

    if st.session_state.processed_video:

        display_processed_video(
            st.session_state.processed_video
        )

    else:

        st.info(
            "Your processed video will appear here."
        )


# --------------------------------------------------
# ANALYTICS
# --------------------------------------------------

elif selected_page == "Analytics":

    st.title("📊 Tracking Analytics")

    st.write(
        "Performance metrics and tracking results "
        "generated by the SILINEXA AI engine."
    )

    stats = st.session_state.processing_stats

    if stats:

        st.success("Video Processing Completed")

        # First row of metrics

        st.subheader("Object Tracking Performance")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Unique Objects Tracked",
                stats.get("unique_objects", 0)
            )

        with col2:
            st.metric(
                "Processed Frames",
                stats.get("processed_frames", 0)
            )

        # Second row of metrics

        st.subheader("Processing Performance")

        col3, col4 = st.columns(2)

        with col3:
            st.metric(
                "Average Processing FPS",
                f"{stats.get('average_fps', 0):.2f}"
            )

        with col4:
            st.metric(
                "Processing Time",
                f"{stats.get('processing_time', 0):.2f} sec"
            )

        st.markdown("---")

        # Video information

        st.subheader("Video Information")

        info1, info2 = st.columns(2)

        with info1:
            st.metric(
                "Original Video FPS",
                f"{stats.get('video_fps', 0):.2f}"
            )

        with info2:
            width = stats.get("video_width", 0)
            height = stats.get("video_height", 0)

            st.metric(
                "Video Resolution",
                f"{width} × {height}"
            )

        st.markdown("---")

        # Processing summary

        st.subheader("Performance Summary")

        st.markdown("""
        <div class="status-card">
            <h3>🎯 Tracking Engine</h3>
            <p>YOLO11n + ByteTrack</p>
            <p>Object detection and identity tracking completed.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="status-card">
            <h3>📹 Video Processing</h3>
            <p>Browser-compatible H.264 MP4</p>
            <p>Annotated tracking video generated successfully.</p>
        </div>
        """, unsafe_allow_html=True)

    else:

        st.info(
            "No analytics available yet. "
            "Go to Video Tracking and process a video first."
        )


# --------------------------------------------------
# ABOUT PROJECT
# --------------------------------------------------

elif selected_page == "About Project":

    st.title("ℹ️ About SILINEXA")

    st.markdown("""
    ## SILINEXA AI Vision

    SILINEXA is an intelligent computer vision project
    designed for object detection and multi-object tracking.

    ### Technologies

    - **Python** — Core programming language
    - **YOLO11n** — Object detection
    - **ByteTrack** — Multi-object tracking
    - **OpenCV** — Video processing and visualization
    - **Streamlit** — Interactive web interface
    - **PyTorch** — Deep learning framework
    - **FFmpeg** — Browser-compatible video encoding

    ### Key Features

    - Object detection
    - Multi-object tracking
    - Unique object identification
    - Object trajectory visualization
    - Tracking statistics
    - Video processing and download
    - Interactive analytics dashboard

    ---

    **SILINEXA — Intelligent Computer Vision**
    """)
