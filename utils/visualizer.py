
import cv2


def get_track_color(track_id):
    """Generate a consistent color for each tracking ID."""

    if track_id is None:
        return (0, 220, 100)

    color = (
        (track_id * 37) % 255,
        (track_id * 67) % 255,
        (track_id * 97) % 255,
    )

    return color


def draw_tracking_results(frame, results):
    """Draw professional bounding boxes and tracking labels."""

    if results.boxes is None or len(results.boxes) == 0:
        return frame

    boxes = results.boxes
    track_ids = boxes.id

    for index, box in enumerate(boxes):

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0].tolist()
        )

        class_id = int(box.cls[0].item())
        class_name = results.names[class_id]
        confidence = float(box.conf[0].item())

        track_id = None

        if track_ids is not None:
            track_id = int(track_ids[index].item())

        color = get_track_color(track_id)

        if track_id is not None:
            label = (
                f"ID {track_id} | "
                f"{class_name} | "
                f"{confidence:.2f}"
            )
        else:
            label = f"{class_name} | {confidence:.2f}"

        # Draw bounding box
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2,
        )

        # Calculate label dimensions
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 2

        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            font,
            font_scale,
            thickness,
        )

        # Keep label inside the frame
        label_y = max(y1, text_height + 12)

        # Draw label background
        cv2.rectangle(
            frame,
            (x1, label_y - text_height - 10),
            (x1 + text_width + 10, label_y + baseline - 5),
            color,
            -1,
        )

        # Draw label text
        cv2.putText(
            frame,
            label,
            (x1 + 5, label_y - 7),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    return frame
