
from src.video_processor import process_video


if __name__ == "__main__":
    process_video(
        input_path="data/input/input_video.mp4",
        output_path="data/output/tracked_output.mp4",
        model_path="yolo11n.pt",
        confidence=0.35,
        image_size=640,
    )
