from ultralytics import YOLO
import cv2
import pickle
import os
import sys
sys.path.append('../')
from utils import measure_distance, get_center_of_bbox


class PlayerTracker:

    def __init__(self , model_path):
        self.model = YOLO(model_path)

    def choose_and_filter_players(self, court_keypoints, player_detections, scan_frames=10, reselect_every=30, roi_polygon=None):
        # Score = bbox_area * overlap_fraction_with_ROI accumulated over scan_frames.
        # Real players spend most of their time inside or overlapping the court ROI.
        # Ball boys stand at the edges — their bbox overlaps the ROI much less.
        import numpy as np
        from collections import defaultdict

        def _roi_overlap(bbox, roi_poly):
            """Fraction of bbox area that lies inside the ROI polygon (0.0–1.0)."""
            if roi_poly is None:
                return 1.0
            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            w, h = max(x2 - x1, 1), max(y2 - y1, 1)
            # Sample a grid of points inside the bbox and test each against the polygon
            xs = np.linspace(x1, x2, min(w, 8))
            ys = np.linspace(y1, y2, min(h, 8))
            inside = 0
            total = 0
            for px in xs:
                for py in ys:
                    total += 1
                    if cv2.pointPolygonTest(roi_poly.astype(np.float32), (float(px), float(py)), False) >= 0:
                        inside += 1
            return inside / total if total > 0 else 0.0

        def _score_ids(frames_slice):
            scores = defaultdict(float)
            for player_dict in frames_slice:
                if not player_dict:
                    continue
                for track_id, bbox in player_dict.items():
                    area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                    overlap = _roi_overlap(bbox, roi_polygon)
                    scores[track_id] += area * overlap
            return scores

        def _best_two(frames_slice):
            scores = _score_ids(frames_slice)
            return set(sorted(scores, key=scores.get, reverse=True)[:2])

        filtered_player_detections = []
        chosen_players = _best_two(player_detections[:scan_frames])

        for i, player_dict in enumerate(player_detections):
            if i > 0 and i % reselect_every == 0:
                window = player_detections[i:i + scan_frames]
                seen_ids = set(tid for f in window for tid in f.keys())

                # Only replace a player if their ID has fully disappeared
                new_chosen = {pid for pid in chosen_players if pid in seen_ids}

                if len(new_chosen) < 2:
                    scores = _score_ids(window)
                    candidates = sorted(
                        (tid for tid in scores if tid not in new_chosen),
                        key=lambda t: scores[t], reverse=True
                    )
                    for c in candidates:
                        new_chosen.add(c)
                        if len(new_chosen) == 2:
                            break

                chosen_players = new_chosen

            filtered_player_dict = {tid: bbox for tid, bbox in player_dict.items()
                                    if tid in chosen_players}
            filtered_player_detections.append(filtered_player_dict)

        return filtered_player_detections

    def detect_frames(self, frames, read_from_stub=False, stub_path=None):
        player_detections = []

        # Check if frames are provided
        if not frames:
            print("No frames provided for detection.")
            return []

            # Load detections from a stub file if specified
        if read_from_stub and stub_path is not None:
            try:
                with open(stub_path, 'rb') as f:
                    player_detections = pickle.load(f)
                return player_detections
            except FileNotFoundError:
                print(f"Warning: The file '{stub_path}' does not exist. Proceeding with frame detection.")
            except Exception as e:
                print(f"An error occurred while loading the stub: {e}")

                # Process each frame to detect players
        for frame in frames:
            player_dict = self.detect_frame(frame)
            player_detections.append(player_dict)

            # Save detections to a stub file if a path is specified
        if stub_path is not None:
            # Create the directory if it doesn't exist
            os.makedirs(os.path.dirname(stub_path), exist_ok=True)
            try:
                with open(stub_path, 'wb') as f:
                    pickle.dump(player_detections, f)
            except Exception as e:
                print(f"An error occurred while saving the stub: {e}")

        return player_detections

    def detect_frame(self,frame):
        results = self.model.track(frame, persist=True)[0]
        id_name_dict = results.names

        player_dict = {}
        for box in results.boxes:
            track_id = int(box.id.tolist()[0])
            result = box.xyxy.tolist()[0]
            object_cls_id = box.cls.tolist()[0]
            object_cls_name = id_name_dict[object_cls_id]
            if object_cls_name == "person":
                player_dict[track_id] = result
        return player_dict

    def draw_bboxes(self, video_frames, player_detections):
        output_video_frames = []
        for frame, player_dict in zip(video_frames, player_detections):
            # Draw Bounding Boxes
            for track_id, bbox in player_dict.items():
                x1, y1, x2, y2 = bbox
                cv2.putText(frame, f"Player ID: {track_id}", (int(bbox[0]), int(bbox[1] - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 3)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 3)
            output_video_frames.append(frame)

        return output_video_frames






