
import time
import cv2


class TrackingStatistics:
    """Calculate and display compact tracking statistics."""

    def __init__(self):
        self.unique_ids = set()
        self.processed_frames = 0
        self.start_time = time.perf_counter()
        self.current_objects = 0
        self.fps = 0.0

    def update(self, results):
        self.processed_frames += 1

        if results.boxes is not None:
            boxes = results.boxes
            self.current_objects = len(boxes)

            if boxes.id is not None:
                track_ids = boxes.id.int().tolist()
                self.unique_ids.update(track_ids)
        else:
            self.current_objects = 0

        elapsed_time = time.perf_counter() - self.start_time

        if elapsed_time > 0:
            self.fps = self.processed_frames / elapsed_time

    def draw(self, frame):
        height, width = frame.shape[:2]

        x, y = 12, 12
        panel_width = min(255, width - 24)
        panel_height = 116

        overlay = frame.copy()

        # Compact dashboard background
        cv2.rectangle(
            overlay,
            (x, y),
            (x + panel_width, y + panel_height),
            (20, 25, 35),
            -1,
        )

        cv2.addWeighted(
            overlay,
            0.78,
            frame,
            0.22,
            0,
            frame,
        )

        # Dashboard border
        cv2.rectangle(
            frame,
            (x, y),
            (x + panel_width, y + panel_height),
            (0, 200, 255),
            1,
        )

        # Heading
        cv2.putText(
            frame,
            "SILINEXA | TRACKING",
            (x + 9, y + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 200, 255),
            1,
            cv2.LINE_AA,
        )

        cv2.line(
            frame,
            (x + 8, y + 27),
            (x + panel_width - 8, y + 27),
            (100, 110, 125),
            1,
        )

        stats = [
            ("Unique Objects", len(self.unique_ids)),
            ("Current Objects", self.current_objects),
            ("Processed Frames", self.processed_frames),
            ("Processing FPS", f"{self.fps:.2f}"),
        ]

        for index, (label, value) in enumerate(stats):
            text_y = y + 46 + index * 17

            cv2.putText(
                frame,
                label,
                (x + 9, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (225, 225, 225),
                1,
                cv2.LINE_AA,
            )

            value_text = str(value)

            (text_width, _), _ = cv2.getTextSize(
                value_text,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                1,
            )

            cv2.putText(
                frame,
                value_text,
                (x + panel_width - text_width - 9, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (0, 255, 150),
                1,
                cv2.LINE_AA,
            )

        return frame
