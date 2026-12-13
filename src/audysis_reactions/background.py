import shutil
import subprocess
import traceback
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from audysis_reactions.face_parts import face_box, row_points, FACE_BOX_POINTS
from audysis_reactions.output import write_output
from audysis_reactions.session import find_session_video, session_dir, OUTPUT_FOLDERS
from audysis_reactions.video import normalize_output_path

BACKGROUND_DEVICE = "cuda"
FPS = 30

SAM2_MODEL = "facebook/sam2.1-hiera-large"
MATANYONE_MODEL = "PeiqingYang/MatAnyone2"

PROCESS_SHORT_SIDE = 480
OUTPUT_SHORT_SIDE = 720
WARMUP_STEPS = 10
MASK_DILATE = 10
MASK_ERODE = 10

#SAM2に与える特徴点
BODY_PROMPT_POINTS = ["shoulder_left", "shoulder_right", "elbow_left", "elbow_right"]
MIN_VISIBILITY = 0.5

BACKGROUND_COLOR = (0, 255, 0)

BACKGROUND_COLUMNS = ["clip_id", "anchor_offset", "background_path", "error"]

SNAPSHOT_COUNT = 3


def target_paths(target: dict) -> tuple[str, Path, Path]:
    video_name = find_session_video(target["session_id"], "listener")["original_name"]
    root = session_dir(target["session_name"]) / "listener"
    return video_name, normalize_output_path(video_name, root / OUTPUT_FOLDERS["listener"]), root / "background"

def background_output_path(video_name: str, output_dir: Path) -> Path:
    return output_dir / (Path(video_name).stem + "-background.csv")

def output_path(target: dict) -> Path:
    video_name, _, output_dir = target_paths(target)
    return background_output_path(video_name, output_dir)

def load_models() -> dict:
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from matanyone2 import MatAnyone2
    sam = SAM2ImagePredictor.from_pretrained(SAM2_MODEL, device = BACKGROUND_DEVICE)
    matting = MatAnyone2.from_pretrained(MATANYONE_MODEL).to(BACKGROUND_DEVICE).eval()
    return {"sam": sam, "matting": matting}

def unload_models(models: dict):
    models.clear()


#人の特徴点を取得する
def person_points(record: dict, short_side: int) -> dict[str, np.ndarray]:
    if str(record["success"]) != "True":
        return {}
    names = [
        name for name in BODY_PROMPT_POINTS
        if pd.notna(record.get(name + "_visibility")) and record[name + "_visibility"] >= MIN_VISIBILITY
    ]
    points = row_points(record, names, short_side)
    box = face_box(row_points(record, FACE_BOX_POINTS, short_side))
    if box is not None:
        points["face"] = box[0]
    return points

#切り抜きを開始するコマを指定する
def find_anchor(records: list[dict], short_side: int) -> tuple[int, np.ndarray]:
    candidates = [person_points(record, short_side) for record in records]
    for required in [{"face", "shoulder_left", "shoulder_right"}, {"face"}]:
        for index, points in enumerate(candidates):
            if required <= points.keys():
                return index, np.array(list(points.values()))
    raise ValueError("人物の位置が分かるコマがありません")

def scaled_size(height: int, width: int, short_side: int) -> tuple[int, int]:
    scale = min(short_side / min(height, width), 1.0)
    return round(height * scale / 2) * 2, round(width * scale / 2) * 2

def resize(image: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(image[None].float(), size = size, mode = "area")[0]

#動画からフレームを読み込み
def read_frames(path: Path) -> tuple[list[torch.Tensor], int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(path.name + "を開けませんでした")
    frames = []
    try:
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        size = scaled_size(height, width, OUTPUT_SHORT_SIDE)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            rgb = torch.from_numpy(frame).to(BACKGROUND_DEVICE).permute(2, 0, 1).flip(0)
            frames.append(resize(rgb, size).round().byte())
    finally:
        cap.release()
    return frames, min(width, height)


#SAM2で背景のマスクを作成する
def first_mask(sam, frame: torch.Tensor, points: np.ndarray, size: tuple[int, int]) -> torch.Tensor:
    from matanyone2.utils.inference_utils import gen_dilate, gen_erosion
    with torch.autocast("cuda", dtype = torch.bfloat16):
        sam.set_image(frame.permute(1, 2, 0).cpu().numpy())
        masks, _, _ = sam.predict(point_coords = points, point_labels = np.ones(len(points)), multimask_output = False)
    mask = cv2.resize((masks[0] > 0).astype(np.uint8) * 255, size[::-1], interpolation = cv2.INTER_NEAREST)
    mask = gen_erosion(gen_dilate(mask, MASK_DILATE, MASK_DILATE), MASK_ERODE, MASK_ERODE)
    return torch.from_numpy(mask).float().to(BACKGROUND_DEVICE)

#各コマで順次背景と切り分ける
def propagate(network, images: list[torch.Tensor], mask: torch.Tensor) -> list[torch.Tensor]:
    from matanyone2 import InferenceCore
    core = InferenceCore(network, cfg = network.cfg, device = BACKGROUND_DEVICE)
    core.step(images[0], mask, objects = [1])
    for _ in range(WARMUP_STEPS + 1):
        output = core.step(images[0], first_frame_pred = True)
    alphas = [core.output_prob_to_mask(output)]
    for image in images[1:]:
        alphas.append(core.output_prob_to_mask(core.step(image)))
    return alphas

#背景を単色に置き換える
def composite(frame: torch.Tensor, alpha: torch.Tensor) -> np.ndarray:
    alpha = F.interpolate(alpha[None, None].float(), size = frame.shape[1:], mode = "bilinear")[0]
    color = torch.tensor(BACKGROUND_COLOR, dtype = torch.float32, device = frame.device)[:, None, None]
    image = frame.float() * alpha + color * (1 - alpha)
    return image.round().clamp(0, 255).byte().permute(1, 2, 0).contiguous().cpu().numpy()

def write_video(frames: list[np.ndarray], path: Path):
    height, width = frames[0].shape[:2]
    with write_output(path) as temp_path:
        command = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(FPS),
            "-i", "-",
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            str(temp_path),
        ]
        subprocess.run(command, input = b"".join(frame.tobytes() for frame in frames), check = True)
        
def remove_clip_background(models: dict, clip_path: Path, records: list[dict], path: Path) -> tuple[int, np.ndarray]:
    frames, source_short_side = read_frames(clip_path)
    if len(frames) != len(records):
        raise ValueError(clip_path.name + "と解析CSVのコマ数が合いません")
    anchor, points = find_anchor(records, source_short_side)
    size = scaled_size(*frames[0].shape[1:], PROCESS_SHORT_SIDE)
    images = [resize(frame, size) / 255 for frame in frames]
    mask = first_mask(models["sam"], frames[anchor], points * (min(frames[0].shape[1:]) / source_short_side), size)

    alphas = propagate(models["matting"], images[anchor:], mask)
    if anchor > 0:
        alphas = propagate(models["matting"], images[anchor::-1], mask)[:0:-1] + alphas
    outputs = [composite(frame, alpha) for frame, alpha in zip(frames, alphas)]
    write_video(outputs, path)
    return anchor, outputs[anchor]

#背景を切り抜いたコマを保存する(3枚)
def write_snapshots(snapshots: list[np.ndarray], video_name: str, output_dir: Path):
    stem = Path(video_name).stem
    for old in output_dir.glob(stem + "-background-*.png"):
        old.unlink()
    indices = sorted(set(np.linspace(0, len(snapshots) - 1, SNAPSHOT_COUNT).round().astype(int)))
    for number, index in enumerate(indices, 1):
        with write_output(output_dir / f"{stem}-background-{number}.png") as temp_path:
            cv2.imwrite(str(temp_path), cv2.cvtColor(snapshots[index], cv2.COLOR_RGB2BGR))


#聞き手の背景を除去する
def run_background(models: dict, target: dict, progress):
    from audysis_reactions import clips
    video_name, csv_path, output_dir = target_paths(target)
    _, clips_dir = clips.target_paths(target)
    clip_table = pd.read_csv(clips.output_path(target)).to_dict("records")
    features = pd.read_csv(csv_path)

    clip_root = output_dir / Path(video_name).stem
    shutil.rmtree(clip_root, ignore_errors = True)
    rows = []
    snapshots = []
    progress(0, len(clip_table))
    with torch.inference_mode(), torch.autocast("cuda"):
        for i, clip in enumerate(clip_table):
            records = features[features["frame"].between(clip["start_frame"], clip["end_frame"])].to_dict("records")
            path = clip_root / (clip["clip_id"] + ".mp4")
            try:
                anchor, snapshot = remove_clip_background(models, clips_dir / clip["clip_path"], records, path)
            except Exception as error:
                traceback.print_exc()
                rows.append({"clip_id": clip["clip_id"], "error": str(error)})
            else:
                snapshots.append(snapshot)
                rows.append({"clip_id": clip["clip_id"], "anchor_offset": anchor,
                             "background_path": path.relative_to(output_dir).as_posix()})
            progress(i + 1, len(clip_table))

    with write_output(background_output_path(video_name, output_dir)) as temp_path:
        pd.DataFrame(rows, columns = BACKGROUND_COLUMNS).to_csv(temp_path, index = False)

    if snapshots:
        write_snapshots(snapshots, video_name, session_dir(target["session_name"]) / "speaker" / OUTPUT_FOLDERS["speaker"])
