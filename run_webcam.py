
import cv2

from src.tracking.tracker import ObjectTracker
from utils.visualizer import draw_tracking_results
from utils.trajectory import TrajectoryTracker
from utils.statistics import TrackingStatistics


def run_webcam(
    camera_index=0,
    model_path="yolo11n.pt",
    confidence=0.35,
    image_size=640,
):
    """Run real-time object detection and tracking using webcam."""

    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        raise RuntimeError(
            "Could not open webcam. Check camera connection or permissions."
        )

    # Request camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    tracker = ObjectTracker(
        model_path=model_path,
        confidence=confidence,
        image_size=image_size,
        device="cpu",
    )

    trajectory_tracker = TrajectoryTracker(
        max_history=30
    )

    statistics = TrackingStatistics()

    print("SILINEXA Live Object Tracking Started!")
    print("Press Q or ESC to exit.")

    try:
        while True:
            success, frame = cap.read()

            if not success:
                print("Could not read frame from webcam.")
                break

            # YOLO + ByteTrack tracking
            results = tracker.track_frame(frame)

            # Update statistics
            statistics.update(results)

            # Draw bounding boxes and tracking IDs
            annotated_frame = draw_tracking_results(
                frame.copy(),
                results,
            )

            # Draw object trajectories
            annotated_frame = trajectory_tracker.update(
                annotated_frame,
                results,
            )

            # Draw statistics dashboard
            annotated_frame = statistics.draw(
                annotated_frame
            )

            # Display live video
            cv2.imshow(
                "SILINEXA | Live Object Tracking",
                annotated_frame,
            )

            # Exit on Q or ESC
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

        print("\nWebcam tracking stopped.")
        print(
            f"Unique objects tracked: {len(statistics.unique_ids)}"
        )
        print(
            f"Processed frames: {statistics.processed_frames}"
        )
        print(
            f"Average processing FPS: {statistics.fps:.2f}"
        )


if __name__ == "__main__":
    run_webcam(
        camera_index=0,
        model_path="yolo11n.pt",
        confidence=0.35,
        image_size=640,
    )
