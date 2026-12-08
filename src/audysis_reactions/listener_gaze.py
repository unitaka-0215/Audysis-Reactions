from pathlib import Path
import cv2
import pandas as pd
from audysis_reactions.face_parsing import create_face_parser, parse_face
from audysis_reactions.face_parts import OcclusionTracker, row_points, row_hands, face_box, blank_occlusion
from audysis_reactions.face_parts import occluded_columns, mask_occluded_frame, is_frontal, OCCLUSION_COLUMNS
from audysis_reactions.gaze import create_l2cs, estimate_gaze, eyes_label, BlinkDetector, GAZE_COLUMNS
from audysis_reactions.output import write_output
from audysis_reactions.pipeline import video_paths
from audysis_reactions.session import find_session_video, session_dir
from audysis_reactions.speaker_stream import OneEuroFilter, ONE_EURO_PARAMS
from audysis_reactions.video import POINTS

GAZE_DEVICE = "cuda"
PROGRESS_FRAMES = 300


def gaze_output_path(video_name: str, output_dir: Path) -> Path:
    return output_dir / (Path(video_name).stem + "-gaze.csv")

def visible_output_path(video_name: str, output_dir: Path) -> Path:
    return output_dir / (Path(video_name).stem + "-visible.csv")

def target_paths(target: dict) -> tuple[str, Path]:
    video_name = find_session_video(target["session_id"], "listener")["original_name"]
    return video_name, session_dir(target["session_name"]) / "listener" / "gaze"

def output_path(target: dict) -> Path:
    video_name, output_dir = target_paths(target)
    return gaze_output_path(video_name, output_dir)

def load_models() -> dict:
    return {"l2cs": create_l2cs(GAZE_DEVICE), "parser": create_face_parser(GAZE_DEVICE)}

def unload_models(models: dict):
    models.clear()

#認識できている目
def open_eyes(occlusion: dict, record: dict, blink: BlinkDetector, suitable: bool) -> list[str]:
    eyes = []
    for side in ["right", "left"]:
        opened = record.get("eye_" + side + "_open")
        if occlusion.get("eye_" + side + "_occluded") is not False or opened is None or pd.isna(opened):
            continue
        if not blink.is_closed(side, float(opened), suitable):
            eyes.append(side)
    return eyes

#視線の値をスムージングする
class GazeSmoother:
    def __init__(self):
        self.filters: dict[str, OneEuroFilter] = {}

    def __call__(self, gaze: dict, t_sec: float) -> dict:
        result = dict(gaze)
        for col in ["gaze_yaw", "gaze_pitch"]:
            if gaze[col] is None:
                self.filters.pop(col, None)
                continue
            if col not in self.filters:
                self.filters[col] = OneEuroFilter(*ONE_EURO_PARAMS["listener_gaze_angle"])
            result[col] = self.filters[col](gaze[col], t_sec)
        return result

#聞き手の視線と隠れ部位を求める
def run_listener_gaze(models: dict, target: dict, progress):
    video_name, output_dir = target_paths(target)
    _, _, fps_path, csv_path = video_paths(target["session_name"], "listener", video_name)
    features = pd.read_csv(csv_path)
    records = features.to_dict("records")

    cap = cv2.VideoCapture(str(fps_path))
    if not cap.isOpened():
        raise ValueError("30fpsの動画を開けませんでした")

    tracker = OcclusionTracker(lambda frame, matrix: parse_face(models["parser"], frame, matrix))
    blink = BlinkDetector()
    smoother = GazeSmoother()
    point_names = list(POINTS.values())
    rows = []
    try:
        for i, record in enumerate(records):
            ret, frame = cap.read()
            if not ret:
                break
            short_side = min(frame.shape[:2])
            row = {"frame": record["frame"], "timestamp_ms": record["timestamp_ms"], "success": record["success"]}

            points = row_points(record, point_names, short_side) if str(record["success"]) == "True" else {}
            occlusion = tracker.measure(frame, points, row_hands(record, short_side), record["timestamp_ms"] / 1000) \
                if points else blank_occlusion()

            suitable = is_frontal(record.get("yaw"), record.get("pitch"))
            eyes = open_eyes(occlusion, record, blink, suitable)
            box = face_box(points)
            gaze = {"gaze_yaw": None, "gaze_pitch": None, "gaze_eyes": eyes_label(eyes)}
            if eyes and box is not None:
                gaze["gaze_yaw"], gaze["gaze_pitch"] = estimate_gaze(models["l2cs"], frame, *box)
            gaze = smoother(gaze, record["timestamp_ms"] / 1000)

            rows.append(row | gaze | occlusion)
            if i % PROGRESS_FRAMES == 0:
                progress(i, len(records))
    finally:
        cap.release()

    if len(rows) != len(records):
        raise ValueError("動画と解析CSVのコマ数が合いません")
    progress(len(records), len(records))

    gaze_df = pd.DataFrame(rows, columns = ["frame", "timestamp_ms", "success"] + GAZE_COLUMNS + OCCLUSION_COLUMNS)
    visible = mask_occluded_frame(features, occluded_columns(point_names, features.columns), gaze_df)
    with write_output(visible_output_path(video_name, output_dir)) as temp_path:
        visible.to_csv(temp_path, index = False)
    with write_output(gaze_output_path(video_name, output_dir)) as temp_path:
        gaze_df.to_csv(temp_path, index = False)
