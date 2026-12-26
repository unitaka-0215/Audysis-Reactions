import cv2
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch import nn
from torchvision.models import resnet18

#BiSeNetの設定
BISENET_REPO = "vivym/face-parsing-bisenet"
BISENET_FILE = "79999_iter.pth"
BISENET_DIR = "models/bisenet"
PARSE_SIZE = 512
PARSE_CLASSES = 19

#顔部位分割の種類
PARSE_LABELS = ["background", "skin", "l_brow", "r_brow", "l_eye", "r_eye", "eye_g", "l_ear", "r_ear", "ear_r",
                "nose", "mouth", "u_lip", "l_lip", "neck", "neck_l", "cloth", "hair", "hat"]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype = np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype = np.float32)


class ConvBNReLU(nn.Module):
    def __init__(self, in_chan: int, out_chan: int, ks: int = 3, padding: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_chan, out_chan, kernel_size = ks, stride = 1, padding = padding, bias = False)
        self.bn = nn.BatchNorm2d(out_chan)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))

class BiSeNetOutput(nn.Module):
    def __init__(self, in_chan: int, mid_chan: int):
        super().__init__()
        self.conv = ConvBNReLU(in_chan, mid_chan)
        self.conv_out = nn.Conv2d(mid_chan, PARSE_CLASSES, kernel_size = 1, bias = False)

    def forward(self, x):
        return self.conv_out(self.conv(x))

class AttentionRefinement(nn.Module):
    def __init__(self, in_chan: int, out_chan: int):
        super().__init__()
        self.conv = ConvBNReLU(in_chan, out_chan)
        self.conv_atten = nn.Conv2d(out_chan, out_chan, kernel_size = 1, bias = False)
        self.bn_atten = nn.BatchNorm2d(out_chan)

    def forward(self, x):
        feat = self.conv(x)
        atten = torch.sigmoid(self.bn_atten(self.conv_atten(F.avg_pool2d(feat, feat.size()[2:]))))
        return feat * atten

#ResNet18(CNN)の特徴を取り出す
class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        base = resnet18()
        self.conv1, self.bn1, self.maxpool = base.conv1, base.bn1, base.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = base.layer1, base.layer2, base.layer3, base.layer4

    def forward(self, x):
        x = self.maxpool(F.relu(self.bn1(self.conv1(x))))
        feat8 = self.layer2(self.layer1(x))
        feat16 = self.layer3(feat8)
        return feat8, feat16, self.layer4(feat16)

class ContextPath(nn.Module):
    def __init__(self):
        super().__init__()
        self.resnet = Backbone()
        self.arm16 = AttentionRefinement(256, 128)
        self.arm32 = AttentionRefinement(512, 128)
        self.conv_head32 = ConvBNReLU(128, 128)
        self.conv_head16 = ConvBNReLU(128, 128)
        self.conv_avg = ConvBNReLU(512, 128, ks = 1, padding = 0)

    def forward(self, x):
        feat8, feat16, feat32 = self.resnet(x)
        avg = self.conv_avg(F.avg_pool2d(feat32, feat32.size()[2:]))
        feat32_sum = self.arm32(feat32) + F.interpolate(avg, feat32.size()[2:], mode = "nearest")
        feat32_up = self.conv_head32(F.interpolate(feat32_sum, feat16.size()[2:], mode = "nearest"))
        feat16_sum = self.arm16(feat16) + feat32_up
        feat16_up = self.conv_head16(F.interpolate(feat16_sum, feat8.size()[2:], mode = "nearest"))
        return feat8, feat16_up

class FeatureFusion(nn.Module):
    def __init__(self, chan: int):
        super().__init__()
        self.convblk = ConvBNReLU(chan, chan, ks = 1, padding = 0)
        self.conv1 = nn.Conv2d(chan, chan // 4, kernel_size = 1, bias = False)
        self.conv2 = nn.Conv2d(chan // 4, chan, kernel_size = 1, bias = False)

    def forward(self, fsp, fcp):
        feat = self.convblk(torch.cat([fsp, fcp], dim = 1))
        atten = torch.sigmoid(self.conv2(F.relu(self.conv1(F.avg_pool2d(feat, feat.size()[2:])))))
        return feat * atten + feat

#顔の領域分割モデル
class BiSeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.cp = ContextPath()
        self.ffm = FeatureFusion(256)
        self.conv_out = BiSeNetOutput(256, 256)
        self.conv_out16 = BiSeNetOutput(128, 64)
        self.conv_out32 = BiSeNetOutput(128, 64)

    def forward(self, x):
        feat8, feat_cp8 = self.cp(x)
        out = self.conv_out(self.ffm(feat8, feat_cp8))
        return F.interpolate(out, x.size()[2:], mode = "bilinear", align_corners = True)


def create_face_parser(device: str) -> BiSeNet:
    path = hf_hub_download(BISENET_REPO, BISENET_FILE, local_dir = BISENET_DIR)
    model = BiSeNet()
    model.load_state_dict(torch.load(path, map_location = "cpu", weights_only = True))
    return model.to(device).eval()

#顔を切り出す変換行列を作る
def crop_matrix(center: np.ndarray, side: float, size: int) -> np.ndarray:
    scale = size / side
    return np.array([[scale, 0, size / 2 - center[0] * scale], [0, scale, size / 2 - center[1] * scale]], dtype = np.float32)

#顔画像の切り出し
def crop_square(frame: np.ndarray, matrix: np.ndarray, size: int) -> np.ndarray:
    return cv2.warpAffine(frame, matrix, (size, size), flags = cv2.INTER_LINEAR, borderValue = (0, 0, 0))

def to_tensor(rgb: np.ndarray, device) -> torch.Tensor:
    image = (rgb.astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0).to(device)

#顔画像の切り出し
def run_face_model(model: nn.Module, frame: np.ndarray, matrix: np.ndarray, size: int):
    crop = crop_square(frame, matrix, size)
    device = next(model.parameters()).device
    return model(to_tensor(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), device))

#切り出した顔を部位に分ける
@torch.no_grad()
def parse_face(model: BiSeNet, frame: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    output = run_face_model(model, frame, matrix, PARSE_SIZE)
    return output[0].argmax(0).to(torch.uint8).cpu().numpy()
