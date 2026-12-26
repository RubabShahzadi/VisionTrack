
import cv2
import subprocess
import time
from pathlib import Path

from imageio_ffmpeg import get_ffmpeg_exe

from src.tracking.tracker import ObjectTracker
from utils.visualizer import draw_tracking_results
from utils.trajectory import TrajectoryTracker
from utils.statistics import TrackingStatistics


def convert_to_browser_mp4(input_path, output_path):

    ffmpeg_exe = get_ffmpeg_exe()

    command = [
        ffmpeg_exe,
        "-y",
        "-i", str(input_path),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-movflags", "+faststart",
        "-an",
        str(output_path),
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "FFmpeg conversion failed:\n" + result.stderr[-2000:]
        )

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError("Converted video was not created.")


def process_video(
    input_path,
    output_path,
    model_path="yolo11n.pt",
    confidence=0.35,
    image_size=640,
):

    start_time = time.time()

    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input video not found: {input_path}"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_output = output_path.with_name(
        output_path.stem + "_opencv_temp.mp4"
    )

    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():
        raise RuntimeError("Could not open input video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        fps = 25.0

    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid video dimensions.")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(temp_output),
        fourcc,
        fps,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create temporary video.")

    tracker = ObjectTracker(
        model_path=model_path,
        confidence=confidence,
        image_size=image_size,
        device="cpu",
    )

    trajectory_tracker = TrajectoryTracker(max_history=30)
    statistics = TrackingStatistics()

    frame_count = 0

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            results = tracker.track_frame(frame)

            statistics.update(results)

            annotated_frame = draw_tracking_results(
                frame.copy(),
                results,
            )

            annotated_frame = trajectory_tracker.update(
                annotated_frame,
                results,
            )

            annotated_frame = statistics.draw(
                annotated_frame
            )

            writer.write(annotated_frame)

            frame_count += 1

            if frame_count % 30 == 0:
                print(
                    f"Processed {frame_count}/{total_frames} frames"
                )

    finally:
        cap.release()
        writer.release()

    if frame_count == 0:
        if temp_output.exists():
            temp_output.unlink()

        raise RuntimeError("No video frames were processed.")

    try:

        print("\nConverting video to browser-compatible H.264...")

        convert_to_browser_mp4(
            temp_output,
            output_path,
        )

    finally:

        if temp_output.exists():
            temp_output.unlink()

    processing_time = time.time() - start_time

    unique_objects = len(statistics.unique_ids)

    average_fps = statistics.fps

    result_data = {
        "unique_objects": unique_objects,
        "processed_frames": frame_count,
        "average_fps": average_fps,
        "processing_time": processing_time,
        "video_fps": fps,
        "video_width": width,
        "video_height": height,
    }

    print("\nVideo processing completed!")
    print(f"Processed frames: {frame_count}")
    print(f"Unique objects tracked: {unique_objects}")
    print(f"Average processing FPS: {average_fps:.2f}")
    print(f"Processing time: {processing_time:.2f} seconds")
    print(f"Output video: {output_path.resolve()}")

    return result_data


if __name__ == "__main__":

    result = process_video(
        input_path="data/input/input_video.mp4",
        output_path="data/output/tracked_output.mp4",
        model_path="yolo11n.pt",
        confidence=0.35,
        image_size=640,
    )

    print("\nTracking Analytics:")
    print(result)
