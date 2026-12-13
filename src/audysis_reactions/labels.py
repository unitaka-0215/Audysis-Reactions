import hashlib
import json
import traceback
from pathlib import Path
import pandas as pd
import torch
from audysis_reactions import actions
from audysis_reactions.output import write_output
from audysis_reactions.pipeline import text_path
from audysis_reactions.session import find_session_video, session_dir

LABELS_DEVICE = "cuda"

QWEN_DIR = "models/qwen3.5-9b"
MAX_NEW_TOKENS = 2048

DEFINITIONS_PATH = Path("labels/definitions.json")
LABEL_FIELDS = ["id", "name", "description", "cues", "speech_cues", "max_delay_sec", "not_this", "examples"]
OTHER_LABEL = "other"

SPEECH_BEFORE_SEC = 5.0

LABEL_COLUMNS = ["clip_id", "group", "kind", "label", "label_name", "start_ms", "end_ms", "observations",
                 "utterance_segments", "utterance_text", "utterance_start_ms", "utterance_end_ms", "delay_ms",
                 "reason", "definitions_version", "error"]

ANSWER_FORMAT = {
    "reactions": [{"label": "ラベルのid", "start": 0.0, "end": 0.0, "observations": ["o1"],
                   "utterances": ["u1"], "reason": "判断の理由"}],
    "others": [{"observation": "o2", "reason": "反応ではない理由"}],
}

#反応の分類のプロンプト
PROMPT = """あなたは会話中の聞き手の反応を分類する担当者です。
次の定義に従って、聞き手のクリップで起きた反応のまとまりと、その時刻を決めてください。

{definitions}

時刻はクリップ開始からの秒です(マイナスはクリップより前)。クリップの長さは{duration:.2f}秒です。
{source}
聞き手の観察結果(id 部位:動き 開始〜終了):
{observations}

話し手の発話(id 開始〜終了 内容):
{utterances}

次の手順で答えてください。
- 同じ時刻に起きた複数の部位の動きが1つの反応なら、1つのまとまりにしてください。
- 反応ごとに、ラベルのid、開始・終了の秒、根拠にした観察のid、応答した発話のid(なければ空)、理由を書いてください。
- 反応に使わなかった観察は、othersに理由とともに書いてください。
- 次の形式のJSONだけを答えてください。
{format}"""

SOURCES = {
    "labels": "",
    "labels_extra": "観察結果は、背景を除去できなかった元の映像から得たものです。\n",
}


def output_path(target: dict) -> Path:
    return session_dir(target["session_name"]) / "common" / "labels" / "labels.csv"

def load_models() -> dict:
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
    quantization = BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_quant_type = "nf4",
                                      bnb_4bit_compute_dtype = torch.bfloat16)
    model = AutoModelForImageTextToText.from_pretrained(
        QWEN_DIR, dtype = torch.bfloat16, quantization_config = quantization, device_map = LABELS_DEVICE)
    return {"model": model.eval(), "tokenizer": AutoTokenizer.from_pretrained(QWEN_DIR)}

def unload_models(models: dict):
    models.clear()


#定義書の読み込みと確認
def load_definitions(path: Path = DEFINITIONS_PATH) -> dict:
    data = json.loads(path.read_text(encoding = "utf-8"))
    ids = [label.get("id") for label in data["labels"]]
    for label in data["labels"]:
        missing = [field for field in LABEL_FIELDS if field not in label]
        if missing:
            raise ValueError(str(label.get("id")) + "の定義に" + "・".join(missing) + "がありません")
    if len(set(ids)) != len(ids):
        raise ValueError("ラベルのidが重複しています")
    if OTHER_LABEL in ids:
        raise ValueError(OTHER_LABEL + "は反応以外の動きに使うため、ラベルのidにできません")
    data["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return data

def definitions_text(definitions: dict) -> str:
    lines = ["規則:"] + ["- " + rule for rule in definitions["rules"]] + ["", "ラベル:"]
    for label in definitions["labels"]:
        lines += [
            "[" + label["id"] + "] " + label["name"],
            "  説明: " + label["description"],
            "  手がかり: " + " / ".join(label["cues"]),
            "  応答する発話: " + " / ".join(label["speech_cues"]),
            "  発話からの遅れ: " + str(label["max_delay_sec"]) + "秒以内",
            "  当てはまらない例: " + " / ".join(label["not_this"]),
            "  例: " + " / ".join(label["examples"]),
        ]
    return "\n".join(lines)


#観察結果を動きごとに分ける
def observations(result: dict) -> list[dict]:
    items = []
    for part, events in result.get("parts", {}).items():
        for event in events:
            for time in event["times"] or [{"start_ms": None, "end_ms": None}]:
                items.append({"id": "o" + str(len(items) + 1), "part": part, "motion": event["motion"],
                              "start_ms": time["start_ms"], "end_ms": time["end_ms"]})
    return items


#各クリップでの発話
def utterances(transcript: pd.DataFrame, clip: dict) -> list[dict]:
    begin = clip["start_ms"] - SPEECH_BEFORE_SEC * 1000
    rows = transcript[(transcript["end_ms"] >= begin) & (transcript["start_ms"] <= clip["end_ms"])]
    return [
        {"id": "u" + str(int(row.transcript_segment)), "segment": int(row.transcript_segment),
         "start_ms": float(row.start_ms), "end_ms": float(row.end_ms), "text": row.text.strip()}
        for row in rows.itertuples() if isinstance(row.text, str) and row.text.strip()
    ]

def seconds(ms: float | None, clip: dict) -> str:
    return "不明" if ms is None else f"{(ms - clip['start_ms']) / 1000:.2f}"

def observation_lines(items: list[dict], clip: dict) -> str:
    return "\n".join(
        f"{o['id']} {actions.PARTS[o['part']]}:{o['motion']} {seconds(o['start_ms'], clip)}〜{seconds(o['end_ms'], clip)}"
        for o in items
    ) or "なし"

def utterance_lines(items: list[dict], clip: dict) -> str:
    return "\n".join(
        f"{u['id']} {seconds(u['start_ms'], clip)}〜{seconds(u['end_ms'], clip)} {u['text']}" for u in items
    ) or "なし"

def build_prompt(definitions: dict, clip: dict, group: str, obs: list[dict], utts: list[dict]) -> str:
    return PROMPT.format(
        definitions = definitions_text(definitions), duration = (clip["end_ms"] - clip["start_ms"]) / 1000,
        source = SOURCES[group], observations = observation_lines(obs, clip), utterances = utterance_lines(utts, clip),
        format = json.dumps(ANSWER_FORMAT, ensure_ascii = False))

def ask_model(models: dict, prompt: str) -> str:
    model, tokenizer = models["model"], models["tokenizer"]
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize = False,
                                         add_generation_prompt = True, enable_thinking = False)
    inputs = tokenizer(text, return_tensors = "pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens = MAX_NEW_TOKENS, do_sample = False)
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens = True)


#LLMの回答の形式を揃える
def ids(values) -> list[str]:
    return [str(value) for value in values] if isinstance(values, list) else []

def reaction_time(reaction: dict, evidence: list[dict], clip: dict) -> tuple[int | None, int | None]:
    duration = int(clip["end_ms"] - clip["start_ms"])
    start = actions.to_ms(reaction.get("start"), int(clip["start_ms"]), duration)
    end = actions.to_ms(reaction.get("end"), int(clip["start_ms"]), duration)
    starts = [o["start_ms"] for o in evidence if o["start_ms"] is not None]
    ends = [o["end_ms"] for o in evidence if o["end_ms"] is not None]
    start = start if start is not None else min(starts, default = None)
    end = end if end is not None else max(ends, default = start)
    if start is not None and end is not None:
        end = max(end, start)
    return start, end

def observation_text(items: list[dict]) -> str:
    return " | ".join(f"{actions.PARTS[o['part']]}:{o['motion']}({o['start_ms']}-{o['end_ms']})" for o in items)

#反応前に起きた発話を記録する
def responded(utts: list[dict], start_ms: int | None, label: dict) -> list[dict]:
    if start_ms is None:
        return []
    limit = label["max_delay_sec"] * 1000
    return [u for u in utts if u["start_ms"] <= start_ms and start_ms - u["end_ms"] <= limit]

def base_row(clip: dict, group: str, definitions: dict) -> dict:
    return {"clip_id": clip["clip_id"], "group": group, "definitions_version": definitions["version"]}

def answer_rows(answer: dict, clip: dict, group: str, definitions: dict, obs: list[dict], utts: list[dict]) -> list[dict]:
    labels = {label["id"]: label for label in definitions["labels"]}
    obs_by_id, utt_by_id = {o["id"]: o for o in obs}, {u["id"]: u for u in utts}
    used = set()
    rows = []
    for reaction in answer.get("reactions") or []:
        if not isinstance(reaction, dict) or reaction.get("label") not in labels:
            continue
        evidence = [obs_by_id[i] for i in ids(reaction.get("observations")) if i in obs_by_id and i not in used]
        if not evidence:
            continue
        label = labels[reaction["label"]]
        start_ms, end_ms = reaction_time(reaction, evidence, clip)
        chosen = [utt_by_id[i] for i in ids(reaction.get("utterances")) if i in utt_by_id]
        speech = responded(chosen, start_ms, label)
        used.update(o["id"] for o in evidence)
        rows.append({
            **base_row(clip, group, definitions), "kind": "reaction", "label": label["id"], "label_name": label["name"],
            "start_ms": start_ms, "end_ms": end_ms, "observations": observation_text(evidence),
            "utterance_segments": "|".join(str(u["segment"]) for u in speech),
            "utterance_text": " / ".join(u["text"] for u in speech),
            "utterance_start_ms": min((u["start_ms"] for u in speech), default = None),
            "utterance_end_ms": max((u["end_ms"] for u in speech), default = None),
            "delay_ms": start_ms - max(u["end_ms"] for u in speech) if speech and start_ms is not None else None,
            "reason": str(reaction.get("reason") or ""),
        })

    reasons = {str(other.get("observation")): str(other.get("reason") or "")
               for other in answer.get("others") or [] if isinstance(other, dict)}
    for o in obs:
        if o["id"] not in used:
            rows.append({**base_row(clip, group, definitions), "kind": "other", "label": OTHER_LABEL,
                         "label_name": "反応以外", "start_ms": o["start_ms"], "end_ms": o["end_ms"],
                         "observations": observation_text([o]), "reason": reasons.get(o["id"], "")})
    return rows


#各クリップの反応を決める
def label_clip(models: dict, definitions: dict, result: dict, group: str, transcript: pd.DataFrame) -> list[dict]:
    if "error" in result:
        return [{**base_row(result, group, definitions), "kind": "error", "error": "観察結果がありません: " + result["error"]}]
    obs = observations(result)
    if not obs:
        return []
    utts = utterances(transcript, result)
    try:
        answer = actions.parse_answer(ask_model(models, build_prompt(definitions, result, group, obs, utts)))
        return answer_rows(answer, result, group, definitions, obs, utts)
    except Exception as error:
        traceback.print_exc()
        return [{**base_row(result, group, definitions), "kind": "error", "error": str(error)}]


#観察結果と発話から反応を記録する
def run_labels(models: dict, target: dict, progress):
    definitions = load_definitions()
    speaker = find_session_video(target["session_id"], "speaker")
    transcript = pd.read_csv(text_path(target["session_name"], speaker["original_name"]))
    observed = json.loads(actions.output_path(target).read_text(encoding = "utf-8"))
    results = [(result, "labels") for result in observed["actions"]] + \
              [(result, "labels_extra") for result in observed["actions_extra"]]

    rows = []
    progress(0, len(results))
    for i, (result, group) in enumerate(results):
        rows += label_clip(models, definitions, result, group, transcript)
        progress(i + 1, len(results))

    table = pd.DataFrame(rows, columns = LABEL_COLUMNS)
    with write_output(output_path(target)) as temp_path:
        table.to_csv(temp_path, index = False, encoding = "utf-8-sig")
