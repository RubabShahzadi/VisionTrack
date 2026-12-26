# VisionTrack
### Intelligent Object Detection and Multi-Object Tracking System

<p align="center">
  <strong>YOLO11n · ByteTrack · OpenCV · PyTorch · Streamlit</strong>
</p>

<p align="center">
  <a href="https://visiontrack-rs.streamlit.app/">Live Application</a> •
  <a href="https://github.com/RubabShahzadi/VisionTrack">GitHub Repository</a>
</p>

---

## Overview

**VisionTrack** is an intelligent computer vision system designed for object detection, multi-object tracking, and video analytics.

The system integrates **YOLO11n** for real-time object detection with **ByteTrack** for associating detected objects across consecutive video frames. It provides persistent tracking identities, bounding box visualization, object trajectory tracking, and performance analytics through an interactive Streamlit dashboard.

The project explores practical applications of computer vision in intelligent surveillance, traffic monitoring, video understanding, and automated visual analysis.

## Live Application

<https://visiontrack-rs.streamlit.app/>

Explore the deployed application to upload videos, process them using the object detection and tracking pipeline, visualize tracking results, and review performance analytics.

## Key Features

- **YOLO11n Object Detection:** Detect objects in video frames using a lightweight YOLO model.
- **ByteTrack Multi-Object Tracking:** Associate detected objects across consecutive frames.
- **Unique Object Identification:** Assign tracking IDs to detected objects.
- **Bounding Box Visualization:** Display colored bounding boxes and object labels.
- **Trajectory Visualization:** Track and visualize the movement history of objects.
- **Video Upload and Processing:** Process uploaded video files through the Streamlit interface.
- **Live Webcam Tracking:** Perform webcam-based object tracking using the standalone Python application.
- **Tracking Analytics:** Monitor unique objects, processed frames, processing FPS, and execution time.
- **Video Export:** Preview and download processed videos in browser-compatible MP4 format.

## System Architecture

```text
             Input Video / Webcam
                      |
                      v
                Video Capture
                      |
                      v
              YOLO11n Detection
                      |
                      v
              ByteTrack Tracking
                      |
                      v
             Unique Object IDs
                      |
             +--------+--------+
             |                 |
             v                 v
       Bounding Boxes      Trajectories
             |                 |
             +--------+--------+
                      |
                      v
              Tracking Statistics
                      |
                      v
             Processed Video Output
                      |
                      v
             Streamlit Dashboard
```

## Technology Stack

| Technology | Application |
|---|---|
| Python | Core implementation |
| YOLO11n | Object detection |
| ByteTrack | Multi-object tracking |
| OpenCV | Video processing and visualization |
| PyTorch | Deep learning framework |
| Ultralytics | YOLO model integration |
| NumPy | Numerical operations |
| Streamlit | Interactive web application |
| FFmpeg | Video encoding and conversion |

## Project Structure

```text
VisionTrack/
│
├── app.py
├── run.py
├── run_webcam.py
│
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
├── yolo11n.pt
├── bus.jpg
│
├── src/
│   ├── __init__.py
│   ├── video_processor.py
│   │
│   └── tracking/
│       ├── __init__.py
│       └── tracker.py
│
└── utils/
    ├── __init__.py
    ├── statistics.py
    ├── trajectory.py
    └── visualizer.py
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/RubabShahzadi/VisionTrack.git
cd VisionTrack
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment

**Windows:**

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Launch the Web Application

```bash
streamlit run app.py
```

Open the local URL provided by Streamlit in your browser.

## Running Webcam Tracking

VisionTrack also supports standalone webcam-based object tracking.

Run:

```bash
python run_webcam.py
```

Press `Q` or `ESC` to stop tracking.

## Performance Evaluation

The following results were recorded during a sample video-processing experiment:

| Evaluation Metric | Observed Result |
|---|---:|
| Unique Objects Tracked | 21 |
| Processed Frames | 62 |
| Average Processing FPS | 18.07 |
| Processing Time | 3.86 seconds |
| Original Video FPS | 30 |
| Video Resolution | 640 × 360 |

*These are sample experimental results, not benchmark guarantees. Performance depends on hardware, video characteristics, model configuration, and processing settings.*

## Application Modules

### 1. Dashboard
Provides an overview of the computer vision system, processing status, and previously processed video.

### 2. Video Tracking
Allows users to upload videos, configure detection parameters, execute tracking, and preview or download the processed output.

### 3. Analytics
Displays tracking statistics and video-processing performance metrics.

### 4. About Project
Provides an overview of the system, technologies, and implemented capabilities.

## Potential Applications

- Intelligent video surveillance
- Traffic monitoring and vehicle tracking
- Pedestrian movement analysis
- Object movement visualization
- Automated video analysis
- Computer vision research and experimentation

## Future Research Directions

Potential extensions of this project include:

- Object class distribution analysis
- Detection confidence evaluation
- Object activity timelines
- Advanced tracking performance evaluation
- Occlusion handling and identity consistency analysis
- Integration with more advanced computer vision models

## Author

**Rubab Shahzadi**

Computer Science Graduate | Software Developer | AI & Computer Vision Enthusiast

- **GitHub:** [RubabShahzadi](https://github.com/RubabShahzadi)
- **Project Repository:** [VisionTrack](https://github.com/RubabShahzadi/VisionTrack)
- **Live Demo:** [VisionTrack Application](https://visiontrack-rs.streamlit.app/)

---

*VisionTrack — Exploring Intelligent Object Detection and Multi-Object Tracking Through Computer Vision.*
