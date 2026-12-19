import json
import math
import traceback
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from audysis_reactions import background, clips, motion
from audysis_reactions.gpu_runner import generate_tokens, register_attention
from audysis_reactions.output import ClipCheckpoint, write_output
from audysis_reactions.session import find_session_video, session_dir, locked_db
from audysis_reactions.video import BLENDSHAPE_COLUMNS

ACTIONS_DEVICE = "cuda"
FPS = 30

QWEN_DIR = "models/qwen3-vl-8b-instruct"
MAX_NEW_TOKENS = None  #もとは1024

IMAGE_FPS = 5
TABLE_FPS = 10
IMAGE_PIXELS = 336 * 448
BLENDSHAPE_COUNT = 6

PARTS = {"head": "頭", "face": "顔", "gaze": "視線", "body": "体", "hands": "手"}

TABLE_COLUMNS = ["pitch", "yaw", "roll", "gaze_yaw", "gaze_pitch", "origin_x", "origin_y", "depth", "breath_phase"]

ANSWER_FORMAT = {
    part: [{"motion": "動きの名前", "times": [[0.0, 0.0]]}] for part in PARTS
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
- 同じ動きは部位ごとに1つのmotionにまとめ、timesには実際に動いた区間だけを[開始秒,終了秒]で並べてください。持続中の状態を各コマで数えないでください。
- 画像と数値で確かめられた動きだけを書き、動きのない部位は空の配列にしてください。
- 次の形式のJSONだけを、改行や字下げ、空白を入れずに1行で答えてください。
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
        QWEN_DIR, dtype = torch.bfloat16, quantization_config = quantization, device_map = ACTIONS_DEVICE,
        use_kernels = False, attn_implementation = register_attention())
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
        format = json.dumps(ANSWER_FORMAT, ensure_ascii = False, separators = (",", ":")))})
    return [{"role": "user", "content": content}]

def ask_model(models: dict, messages: list[dict]) -> str:
    model, processor = models["model"], models["processor"]
    inputs = processor.apply_chat_template(messages, tokenize = True, add_generation_prompt = True,
                                           return_dict = True, return_tensors = "pt").to(model.device)
    max_new_tokens = MAX_NEW_TOKENS
    if max_new_tokens is None:
        max_new_tokens = model.config.text_config.max_position_embeddings - inputs["input_ids"].shape[1]
    answer = generate_tokens(model, inputs, max_new_tokens, "actions")
    return processor.decode(answer[0], skip_special_tokens = True)


#回答の形式を揃える
def parse_answer(text: str) -> dict:
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].removeprefix("json").strip()
    answer = json.loads(text)
    if not isinstance(answer, dict):
        raise ValueError("回答はJSONオブジェクトである必要があります")
    return answer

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
        if isinstance(time, (list, tuple)) and time:
            begin, finish = time[0], time[1] if len(time) > 1 else None
        elif isinstance(time, dict):
            begin, finish = time.get("start"), time.get("end")
        else:
            continue
        begin, finish = to_ms(begin, start_ms, duration_ms), to_ms(finish, start_ms, duration_ms)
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
        events = answer.get(part)
        if not isinstance(events, list):
            raise ValueError(f"{part}の動作一覧がありません")
        grouped = {}
        for event in events:
            if not isinstance(event, dict) or not isinstance(event.get("motion"), str):
                raise ValueError(f"{part}の動作が不正です")
            times = event.get("times")
            if not isinstance(times, list) or not times or any(
                not isinstance(pair, list) or len(pair) != 2
                or not all(type(v) in (int, float) and math.isfinite(v) for v in pair)
                or pair[0] > pair[1] for pair in times
            ):
                raise ValueError(f"{part}の動作時刻が不正です")
            item = to_event(event, start_ms, duration_ms)
            if not item:
                raise ValueError(f"{part}の動作名が空です")
            grouped.setdefault(item["motion"], []).extend(item["times"])
        parts[part] = [{"motion": name, "count": len(times), "times": times}
                       for name, times in grouped.items()]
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
        messages = build_messages(frames, table, seconds, source)
        for attempt in range(2):
            text = ask_model(models, messages)
            result["answer"] = text
            try:
                result["parts"] = to_parts(parse_answer(text), result["start_ms"], result["end_ms"] - result["start_ms"])
                break
            except ValueError:
                if attempt:
                    raise
                messages[0]["content"].append({"type": "text", "text":
                    "再回答。全5部位を含む完全なJSONのみ。各timesは開始秒と終了秒の数値のペアの配列にしてください。"})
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
    checkpoint = ClipCheckpoint(output_path(target), target, [Path(__file__), clips.output_path(target), motion.output_path(target)])

    results = {"actions": [], "actions_extra": []}
    progress(0, len(clip_table))
    for i, clip in enumerate(clip_table):
        table = motion_table[motion_table["frame"].between(clip["start_frame"], clip["end_frame"])].reset_index(drop = True)
        video = backgrounds.get(clip["clip_id"])
        group, source = ("actions", "background") if video else ("actions_extra", "clip")
        video = video or clips_dir / clip["clip_path"]
        key = f"{clip['clip_id']}:{source}:{video.stat().st_mtime_ns}" if video.is_file() else None
        result = checkpoint.items.get(key)
        if result is None:
            result = judge_clip(models, clip, video, table, source)
            if key and "error" not in result:
                checkpoint.save(key, result)
        results[group].append(result)
        progress(i + 1, len(clip_table))

    record_judged(results["actions"] + results["actions_extra"])
    output = {"video": video_name, "model": QWEN_DIR, "parts": PARTS, **results}
    with write_output(output_path(target)) as temp_path:
        temp_path.write_text(json.dumps(output, ensure_ascii = False, indent = 2), encoding = "utf-8")
    checkpoint.finish()
