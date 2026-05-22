import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import cv2

from utils import read_video, save_video
from trackers import PlayerTracker
from court_line_detector import CourtLineDetector, EdgeCourtDetector


def main():

    # -----------------------------
    # INPUT VIDEO
    # -----------------------------
    input_video_path = "inputs\\input_video.mp4"
    video_name = os.path.splitext(os.path.basename(input_video_path))[0]

    # Read full video (NO frame skipping)
    video_frames = read_video(input_video_path)

    # -----------------------------
    # COURT DETECTION
    # -----------------------------
    court_model_path = "models/keypoints_model.pth"

    court_line_detector = CourtLineDetector(court_model_path)

    # Run ResNet50 ONCE on first frame to get 14 keypoints → used for:
    #   1. Filtering players (choose_and_filter_players)
    #   2. Building the ROI polygon for the edge detector
    court_keypoints = court_line_detector.predict(video_frames[0])

    # Initialise the edge detector — all parameters come from config.py
    edge_detector = EdgeCourtDetector()
    edge_detector.set_roi_from_keypoints(court_keypoints)

    # -----------------------------
    # PLAYER DETECTION
    # -----------------------------
    # Nano model = much faster on Mac
    player_tracker = PlayerTracker(model_path='yolov8n.pt')

    # Detect players
    player_detections = player_tracker.detect_frames(
        video_frames,
        read_from_stub=True,
        stub_path=f"tracker_stubs/{video_name}_player_detections.pkl"
    )

    # Keep only the 2 tennis players
    player_detections = player_tracker.choose_and_filter_players(
        court_keypoints,
        player_detections,
        roi_polygon=edge_detector.roi_polygon
    )

    # -----------------------------
    # DRAW COURT LINES (edge detector)
    # Run on clean original frames so Canny doesn't pick up player bounding boxes
    # -----------------------------
    output_video_frames = edge_detector.draw_lines_on_video(video_frames)

    # -----------------------------
    # DRAW PLAYER BOXES (on top of court lines)
    # -----------------------------
    output_video_frames = player_tracker.draw_bboxes(
        output_video_frames,
        player_detections
    )

    # -----------------------------
    # DRAW FRAME NUMBER
    # -----------------------------
    for i, frame in enumerate(output_video_frames):

        cv2.putText(
            frame,
            f"Frame: {i}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    # -----------------------------
    # SAVE OUTPUT VIDEO
    # -----------------------------
    os.makedirs("output_videos", exist_ok=True)

    output_video_path = "output_videos/output_video_fixed_3.mp4"

    save_video(
        output_video_frames,
        output_video_path
    )

    print(f"Finished! Video saved to: {output_video_path}")


if __name__ == "__main__":
    main()