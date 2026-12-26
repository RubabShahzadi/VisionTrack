
from ultralytics import YOLO


class ObjectTracker:
    """YOLO-based object detection with ByteTrack object tracking."""

    def __init__(
        self,
        model_path="yolo11n.pt",
        tracker_config="bytetrack.yaml",
        confidence=0.35,
        image_size=640,
        device="cpu",
    ):
        self.model = YOLO(model_path)
        self.tracker_config = tracker_config
        self.confidence = confidence
        self.image_size = image_size
        self.device = device

    def track_frame(self, frame):
        """
        Detect and track objects in a video frame.

        persist=True maintains tracking identities across frames.
        """
        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_config,
            conf=self.confidence,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )

        return results[0]
