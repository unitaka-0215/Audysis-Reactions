import math
import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn
from torchvision.models import resnet50
from audysis_reactions.face_parsing import crop_matrix, to_tensor
from audysis_reactions.face_parts import RunningMedian, is_frontal

#L2CS-Netの設定
L2CS_REPO = "py-feat/l2cs"
L2CS_FILE = "l2cs_gaze360_resnet50.safetensors"
L2CS_DIR = "models/l2cs"
L2CS_SIZE = 448
L2CS_BINS = 90
L2CS_FACE_SCALE = 1.2

#画像の右・上が正
L2CS_YAW_SIGN = -1
L2CS_PITCH_SIGN = 1
HEAD_YAW_SIGN = 1
HEAD_PITCH_SIGN = -1

#虹彩から目の角度を求める設定
EYE_WIDTH_TO_RADIUS = 2.5
EYE_OPEN_DROP_RATIO = 0.5
EYE_ANGLE_MAX = 45.0

GAZE_COLUMNS = ["gaze_yaw", "gaze_pitch", "gaze_eyes"]

#虹彩・目尻・目頭に用いる特徴点s
EYE_SIDES = [("right", 1, 468, 33, 133), ("left", -1, 473, 263, 362)]
FOREHEAD, CHIN = 10, 152


#L2CS-Netを用いた視線推定
class L2CS(nn.Module):
    def __init__(self):
        super().__init__()
        base = resnet50()
        self.conv1, self.bn1, self.relu, self.maxpool = base.conv1, base.bn1, base.relu, base.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = base.layer1, base.layer2, base.layer3, base.layer4
        self.avgpool = base.avgpool
        self.fc_yaw_gaze = nn.Linear(2048, L2CS_BINS)
        self.fc_pitch_gaze = nn.Linear(2048, L2CS_BINS)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = torch.flatten(self.avgpool(x), 1)
        return self.fc_yaw_gaze(x), self.fc_pitch_gaze(x)


def create_l2cs(device: str) -> L2CS:
    state = load_file(hf_hub_download(L2CS_REPO, L2CS_FILE, local_dir = L2CS_DIR))
    state = {key: value for key, value in state.items() if not key.startswith("fc_finetune")}
    model = L2CS()
    model.load_state_dict(state)
    return model.to(device).eval()

#"視線の角度を推定する"
def bins_to_degrees(logits: torch.Tensor) -> float:
    index = torch.arange(L2CS_BINS, device = logits.device, dtype = torch.float32)
    return float((torch.softmax(logits[0], dim = 0) * index).sum()) * 4 - 180

@torch.no_grad()
def estimate_gaze(model: L2CS, frame: np.ndarray, center: np.ndarray, size: float) -> tuple[float, float]:
    matrix = crop_matrix(center, size * L2CS_FACE_SCALE, L2CS_SIZE)
    crop = cv2.warpAffine(frame, matrix, (L2CS_SIZE, L2CS_SIZE), flags = cv2.INTER_LINEAR, borderValue = (0, 0, 0))
    device = next(model.parameters()).device
    yaw_logits, pitch_logits = model(to_tensor(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), device))
    return L2CS_YAW_SIGN * bins_to_degrees(yaw_logits), L2CS_PITCH_SIGN * bins_to_degrees(pitch_logits)

def eyes_label(sides: list[str]) -> str:
    if len(sides) == 2:
        return "both"
    return sides[0] if sides else "none"


#頭の向きと虹彩位置を用いる""
def point3d(landmarks: list[dict], index: int) -> np.ndarray:
    return np.array([landmarks[index]["pixel_x"], landmarks[index]["pixel_y"], landmarks[index]["pixel_z"]])

#虹彩の位置を目の幅で割った比率
def iris_ratio_3d(landmarks: list[dict], iris: int, outer: int, inner: int) -> tuple[float, float]:
    outer_point, inner_point = point3d(landmarks, outer), point3d(landmarks, inner)
    eye = inner_point - outer_point
    width = float(np.linalg.norm(eye))
    axis = eye / width
    up = point3d(landmarks, FOREHEAD) - point3d(landmarks, CHIN)
    up -= np.dot(up, axis) * axis
    up /= np.linalg.norm(up)
    offset = point3d(landmarks, iris) - (outer_point + inner_point) / 2
    return float(np.dot(offset, axis)) / width, float(np.dot(offset, up)) / width


#瞬きの状態を取得する
class BlinkDetector:
    def __init__(self):
        self.opens = {side: RunningMedian() for side, *_ in EYE_SIDES}

    def is_closed(self, side: str, opened: float, suitable: bool) -> bool:
        baseline = self.opens[side]
        reference = baseline.median()
        closed = reference is not None and opened < reference * EYE_OPEN_DROP_RATIO
        baseline.update(opened, suitable and not closed)
        return opened < baseline.median() * EYE_OPEN_DROP_RATIO


class IrisGaze:
    def __init__(self):
        self.centers = {(side, axis): RunningMedian() for side, *_ in EYE_SIDES for axis in ["h", "v"]}
        self.blink = BlinkDetector()

    def eye_angle(self, side: str, axis: str, value: float, suitable: bool) -> float | None:
        center = self.centers[(side, axis)]
        center.update(value, suitable)
        ratio = (value - center.median()) * EYE_WIDTH_TO_RADIUS
        if abs(ratio) > math.sin(math.radians(EYE_ANGLE_MAX)):
            return None
        return math.degrees(math.asin(ratio))

    #使い回しコマで基準を更新しない
    def __call__(self, row: dict, landmarks: list[dict] | None, fresh: bool = True) -> dict:
        eyes = []
        suitable = fresh and is_frontal(row.get("yaw"), row.get("pitch"))
        for side, sign, iris, outer, inner in EYE_SIDES if landmarks is not None else []:
            opened = row.get("eye_" + side + "_open")
            if row.get("gaze_" + side + "_h") is None or opened is None or self.blink.is_closed(side, opened, suitable):
                continue
            h, v = iris_ratio_3d(landmarks, iris, outer, inner)
            yaw, pitch = self.eye_angle(side, "h", h, suitable), self.eye_angle(side, "v", v, suitable)
            if yaw is not None and pitch is not None:
                eyes.append((side, sign * yaw, pitch))

        if not eyes or row.get("yaw") is None or row.get("pitch") is None:
            return {"gaze_yaw": None, "gaze_pitch": None, "gaze_eyes": eyes_label([side for side, _, _ in eyes])}
        return {
            "gaze_yaw": HEAD_YAW_SIGN * row["yaw"] + float(np.mean([yaw for _, yaw, _ in eyes])),
            "gaze_pitch": HEAD_PITCH_SIGN * row["pitch"] + float(np.mean([pitch for _, _, pitch in eyes])),
            "gaze_eyes": eyes_label([side for side, _, _ in eyes]),
        }
