
from collections import defaultdict, deque

import cv2
from utils.visualizer import get_track_color


class TrajectoryTracker:
    """Store and draw color-coded movement trajectories."""

    def __init__(self, max_history=30):
        self.trajectories = defaultdict(
            lambda: deque(maxlen=max_history)
        )

    def update(self, frame, results):

        if results.boxes is None or results.boxes.id is None:
            return frame

        boxes = results.boxes

        for index, box in enumerate(boxes):

            track_id = int(boxes.id[index].item())

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            self.trajectories[track_id].append(
                (center_x, center_y)
            )

        # Draw color-coded trajectory lines
        for track_id, points in self.trajectories.items():

            color = get_track_color(track_id)

            for i in range(1, len(points)):

                cv2.line(
                    frame,
                    points[i - 1],
                    points[i],
                    color,
                    2,
                    cv2.LINE_AA,
                )

            # Draw current trajectory point
            if points:
                cv2.circle(
                    frame,
                    points[-1],
                    4,
                    color,
                    -1,
                )

        return frame
