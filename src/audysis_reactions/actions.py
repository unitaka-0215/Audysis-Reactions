import json
import traceback
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from audysis_reactions import background, clips, motion
from audysis_reactions.output import write_output
from audysis_reactions.session import find_session_video, session_dir, locked_db
from audysis_reactions.video import BLENDSHAPE_COLUMNS

ACTIONS_DEVICE = "cuda"
FPS = 30

QWEN_DIR = "models/qwen3-vl-8b-instruct"
MAX_NEW_TOKENS = 1024

IMAGE_FPS = 5
TABLE_FPS = 10
IMAGE_PIXELS = 336 * 448
BLENDSHAPE_COUNT = 6

PARTS = {"head": "頭", "face": "顔", "gaze": "視線", "body": "体", "hands": "手"}

TABLE_COLUMNS = ["pitch", "yaw", "roll", "gaze_yaw", "gaze_pitch", "origin_x", "origin_y", "depth", "breath_phase"]

ANSWER_FORMAT = {
    part: [{"motion": "動きの名前", "count": 1, "times": [{"start": 0.0, "end": 0.0}]}] for part in PARTS
}

#動作判定のプロンプト
PROMPT_HEAD = """これは会話を聞いている人(聞き手)のクリップです。長さは{duration:.2f}秒です。
{source}
各画像の直前に、クリップ開始からの時刻(秒)を書いています。"""

PROMPT_TABLE = """次の表は、同じクリップを数値で測ったものです(tはクリップ開始からの秒)。
pitch・yaw・rollは頭の角度(度)、gaze_yaw・gaze_pitchは視線の角度(度、画像の右・上が正)、
origin_x・origin_yは頭の画像上の位置、depthは頭の奥行き、breath_phaseは1が吸う・0が吐く、
bs_で始まる列は表情の強さ(0〜1)です。
{table}"""

PROMPT_QUESTION = """画像と数値をもとに、頭・顔・視線・体・手の部位ごとに、どう動いたかを答えてください。
- motionは「うなずき」「首をかしげる」「笑う」「まばたき」「視線をそらす」「前かがみになる」「手を口元に当てる」のような短い日本語にしてください。
- 同じ動きを繰り返したときは1つにまとめ、countに回数、timesに1回ごとの開始・終了の秒を書いてください。
- 画像と数値で確かめられた動きだけを書き、動きのない部位は空の配列にしてください。
- 次の形式のJSONだけを答えてください。
{format}"""

SOURCES = {
    "background": "背景は緑一色に塗りつぶしてあります。",
    "clip": "背景を除去できなかったため、元の映像のままです。",
}


def target_paths(target: dict) -> tuple[str, Path]:
    video_name = find_session_video(target["session_id"], "listener")["original_name"]
    return video_name, session_dir(target["session_name"]) / "listener" / "actions"

def output_path(target: dict) -> Path:
    _, output_dir = target_paths(target)
    return output_dir / "actions.json"

def load_models() -> dict:
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    quantization = BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_quant_type = "nf4",
                                      bnb_4bit_compute_dtype = torch.bfloat16)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        QWEN_DIR, dtype = torch.bfloat16, quantization_config = quantization, device_map = ACTIONS_DEVICE)
    return {"model": model.eval(), "processor": AutoProcessor.from_pretrained(QWEN_DIR)}

def unload_models(models: dict):
    models.clear()


#動画の読み込み
def read_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(path.name + "を開けませんでした")
    frames = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
    finally:
        cap.release()
    return frames

def to_image(frame: np.ndarray) -> Image.Image:
    height, width = frame.shape[:2]
    scale = min((IMAGE_PIXELS / (height * width)) ** 0.5, 1.0)
    size = (round(width * scale), round(height * scale))
    return Image.fromarray(cv2.cvtColor(cv2.resize(frame, size, interpolation = cv2.INTER_AREA), cv2.COLOR_BGR2RGB))

def sample_indices(total: int, fps: int) -> np.ndarray:
    return np.arange(0, total, max(round(FPS / fps), 1))

#動きの大きい表情を取得する
def active_blendshapes(table: pd.DataFrame) -> list[str]:
    spread = table[BLENDSHAPE_COLUMNS].astype(float).agg(lambda col: col.max() - col.min())
    return spread.dropna().nlargest(BLENDSHAPE_COUNT).index.tolist()

def motion_text(table: pd.DataFrame, seconds: np.ndarray) -> str:
    columns = TABLE_COLUMNS + active_blendshapes(table)
    rows = table[columns].astype(float).iloc[sample_indices(len(table), TABLE_FPS)].round(2)
    rows.insert(0, "t", seconds[rows.index].round(2))
    return rows.to_csv(index = False)


#VLMにプロンプトを送る
def build_messages(frames: list[np.ndarray], table: pd.DataFrame, seconds: np.ndarray, source: str) -> list[dict]:
    content = [{"type": "text", "text": PROMPT_HEAD.format(duration = seconds[-1], source = SOURCES[source])}]
    for index in sample_indices(len(frames), IMAGE_FPS):
        content.append({"type": "text", "text": f"{seconds[index]:.2f}秒"})
        content.append({"type": "image", "image": to_image(frames[index])})
    content.append({"type": "text", "text": PROMPT_TABLE.format(table = motion_text(table, seconds))})
    content.append({"type": "text", "text": PROMPT_QUESTION.format(
        format = json.dumps(ANSWER_FORMAT, ensure_ascii = False))})
    return [{"role": "user", "content": content}]

def ask_model(models: dict, messages: list[dict]) -> str:
    model, processor = models["model"], models["processor"]
    inputs = processor.apply_chat_template(messages, tokenize = True, add_generation_prompt = True,
                                           return_dict = True, return_tensors = "pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens = MAX_NEW_TOKENS, do_sample = False)
    answer = output[0][inputs["input_ids"].shape[1]:]
    return processor.decode(answer, skip_special_tokens = True)


#回答の形式を揃える
def parse_answer(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("回答にJSONがありません")
    return json.loads(text[start:end + 1])

def to_ms(value, start_ms: int, duration_ms: int) -> int | None:
    try:
        offset = round(float(value) * 1000)
    except (TypeError, ValueError):
        return None
    return start_ms + min(max(offset, 0), duration_ms)

def to_event(event: dict, start_ms: int, duration_ms: int) -> dict | None:
    if not isinstance(event, dict) or not str(event.get("motion") or "").strip():
        return None
    times = []
    for time in event.get("times") or []:
        if not isinstance(time, dict):
            continue
        begin, finish = to_ms(time.get("start"), start_ms, duration_ms), to_ms(time.get("end"), start_ms, duration_ms)
        if begin is not None:
            times.append({"start_ms": begin, "end_ms": max(finish if finish is not None else begin, begin)})
    try:
        count = int(event.get("count"))
    except (TypeError, ValueError):
        count = 0
    return {"motion": str(event["motion"]).strip(), "count": len(times) or count, "times": times}

def to_parts(answer: dict, start_ms: int, duration_ms: int) -> dict:
    parts = {}
    for part in PARTS:
        events = answer.get(part) or []
        parts[part] = [e for e in (to_event(event, start_ms, duration_ms) for event in events) if e]
    return parts


#クリップの動きを判定する
def judge_clip(models: dict, clip: dict, video_path: Path, table: pd.DataFrame, source: str) -> dict:
    result = {
        "clip_id": clip["clip_id"], "start_frame": int(clip["start_frame"]), "end_frame": int(clip["end_frame"]),
        "start_ms": int(clip["start_ms"]), "end_ms": int(clip["end_ms"]),
        "random_negative": int(clip["random_negative"]), "source": source, "video_path": video_path.as_posix(),
    }
    try:
        frames = read_frames(video_path)
        if len(frames) != len(table):
            raise ValueError(video_path.name + "とmotion表のコマ数が合いません")
        seconds = (table["timestamp_ms"].to_numpy(dtype = float) - clip["start_ms"]) / 1000
        text = ask_model(models, build_messages(frames, table, seconds, source))
        result["answer"] = text
        result["parts"] = to_parts(parse_answer(text), int(clip["start_ms"]), int(clip["end_ms"] - clip["start_ms"]))
    except Exception as error:
        traceback.print_exc()
        result["error"] = str(error)
    return result

def background_videos(target: dict) -> dict[str, Path]:
    _, _, background_dir = background.target_paths(target)
    rows = pd.read_csv(background.output_path(target)).to_dict("records")
    paths = {}
    for row in rows:
        if isinstance(row.get("background_path"), str) and (background_dir / row["background_path"]).exists():
            paths[row["clip_id"]] = background_dir / row["background_path"]
    return paths

def record_judged(results: list[dict]):
    with locked_db() as db:
        for result in results:
            if "parts" in result:
                db["clips"].update(result["clip_id"], {"vlm_judge_count": 1,
                                                       "vlm_extra_judged": int(result["source"] == "clip")})


#聞き手動作を部位ごとに判定する
def run_actions(models: dict, target: dict, progress):
    video_name, _ = target_paths(target)
    _, clips_dir = clips.target_paths(target)
    clip_table = pd.read_csv(clips.output_path(target)).to_dict("records")
    motion_table = pd.read_csv(motion.output_path(target))
    backgrounds = background_videos(target)

    results = {"actions": [], "actions_extra": []}
    progress(0, len(clip_table))
    for i, clip in enumerate(clip_table):
        table = motion_table[motion_table["frame"].between(clip["start_frame"], clip["end_frame"])].reset_index(drop = True)
        if clip["clip_id"] in backgrounds:
            results["actions"].append(judge_clip(models, clip, backgrounds[clip["clip_id"]], table, "background"))
        else:
            results["actions_extra"].append(judge_clip(models, clip, clips_dir / clip["clip_path"], table, "clip"))
        progress(i + 1, len(clip_table))

    record_judged(results["actions"] + results["actions_extra"])
    output = {"video": video_name, "model": QWEN_DIR, "parts": PARTS, **results}
    with write_output(output_path(target)) as temp_path:
        temp_path.write_text(json.dumps(output, ensure_ascii = False, indent = 2), encoding = "utf-8")
