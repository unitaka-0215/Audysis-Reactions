import hashlib
import json
import os
import math
import traceback
from pathlib import Path
import pandas as pd
import torch
from audysis_reactions import actions
from audysis_reactions.gpu_runner import generate_tokens, register_attention
from audysis_reactions.output import ClipCheckpoint, write_output
from audysis_reactions.pipeline import text_path
from audysis_reactions.session import find_session_video, session_dir

LABELS_DEVICE = "cuda"

QWEN_DIR = "models/qwen3.5-9b"
MAX_NEW_TOKENS = None

DEFINITIONS_PATH = Path("labels/definitions.json")
LABEL_FIELDS = ["id", "name", "description", "cues", "speech_cues", "max_delay_sec", "not_this", "examples"]
OTHER_LABEL = "other"

SPEECH_BEFORE_SEC = 5.0

OTHER_REASONS = False

LABEL_COLUMNS = ["clip_id", "group", "kind", "label", "label_name", "start_ms", "end_ms", "observations",
                 "utterance_segments", "utterance_text", "utterance_start_ms", "utterance_end_ms", "delay_ms",
                 "reason", "definitions_version", "error"]

ANSWER_FORMAT = {
    "reactions": [{"label": "ラベルのid", "start": 0.0, "end": 0.0, "observations": ["o1"],
                   "utterances": ["u1"], "reason": "短い根拠"}],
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
- 反応ごとに、ラベルのid、開始・終了の秒、根拠にした観察のid、応答した発話のid(なければ空)、理由を書いてください。reasonは根拠を20文字以内の短句で記述し、説明・補足・自己訂正は禁止。各観察idは一度だけ使用。
{others_step}- 次の形式のJSONだけを答えてください。
{format}"""

OTHERS_STEP = "- 反応に使わなかった観察は、othersに理由とともに書いてください。\n"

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
        QWEN_DIR, dtype = torch.bfloat16, quantization_config = quantization, device_map = LABELS_DEVICE,
        use_kernels = False, attn_implementation = register_attention())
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

def answer_format() -> dict:
    return ANSWER_FORMAT if OTHER_REASONS else {"reactions": ANSWER_FORMAT["reactions"]}

def build_prompt(definitions: dict, clip: dict, group: str, obs: list[dict], utts: list[dict]) -> str:
    return PROMPT.format(
        definitions = definitions_text(definitions), duration = (clip["end_ms"] - clip["start_ms"]) / 1000,
        source = SOURCES[group], observations = observation_lines(obs, clip), utterances = utterance_lines(utts, clip),
        others_step = OTHERS_STEP if OTHER_REASONS else "",
        format = json.dumps(answer_format(), ensure_ascii = False))

def ask_models(models: dict, prompts: list[str]) -> list[str]:
    model, tokenizer = models["model"], models["tokenizer"]
    texts = [tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize = False,
                                         add_generation_prompt = True, enable_thinking = False) for prompt in prompts]
    tokenizer.padding_side = "left"
    inputs = tokenizer(texts, padding = True, return_tensors = "pt").to(model.device)
    eos = model.generation_config.eos_token_id
    stop_ids = list(eos) if isinstance(eos, (list, tuple)) else ([] if eos is None else [eos])
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in stop_ids:
        stop_ids.append(tokenizer.eos_token_id)
    max_new_tokens = MAX_NEW_TOKENS
    if max_new_tokens is None:
        max_new_tokens = model.config.text_config.max_position_embeddings - inputs["input_ids"].shape[1]
    if max_new_tokens < 1:
        raise ValueError("分類の入力がモデルの最大コンテキスト長に達しています")
    answer = generate_tokens(model, inputs, max_new_tokens, "labels",
                             eos_token_id = stop_ids or None, pad_token_id = tokenizer.pad_token_id)
    return tokenizer.batch_decode(answer, skip_special_tokens = True)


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


def validated_answer(text, definitions, obs, utts):
    answer = actions.parse_answer(text)
    if not isinstance(answer.get("reactions"), list):
        raise ValueError("reactionsがありません")
    valid_labels = {label["id"] for label in definitions["labels"]}
    observed = {item["id"] for item in obs}
    spoken = {item["id"] for item in utts}
    for reaction in answer["reactions"]:
        if not isinstance(reaction, dict) or not isinstance(reaction.get("label"), str) or reaction["label"] not in valid_labels:
            raise ValueError("分類ラベルが不正です")
        for field, allowed in (("observations", observed), ("utterances", spoken)):
            refs = reaction.get(field)
            if not isinstance(refs, list) or any(not isinstance(v, str) or v not in allowed for v in refs):
                raise ValueError(f"{field}の参照が不正です")
        if not reaction["observations"] or not isinstance(reaction.get("reason"), str):
            raise ValueError("観察または理由がありません")
        if not all(type(reaction.get(k)) in (int, float) and math.isfinite(reaction[k]) for k in ("start", "end")):
            raise ValueError("反応時刻が不正です")
        if reaction["end"] < reaction["start"]:
            raise ValueError("反応時刻が逆転しています")
    if not isinstance(answer.get("others", []), list):
        raise ValueError("othersが不正です")
    return answer


def label_group(models, definitions, results, transcript):
    rows = [[] for _ in results]
    pending = []
    for i, (clip, group) in enumerate(results):
        if "error" in clip:
            rows[i] = [{**base_row(clip, group, definitions), "kind": "error",
                        "error": "観察結果がありません: " + clip["error"]}]
            continue
        obs = observations(clip)
        if obs:
            utts = utterances(transcript, clip)
            pending.append((i, obs, utts, build_prompt(definitions, clip, group, obs, utts)))

    answers = {}
    if len(pending) == 2:
        try:
            answers = dict(zip((item[0] for item in pending), ask_models(models, [item[3] for item in pending]), strict=True))
        except torch.cuda.OutOfMemoryError:
            models["single_only"] = True
            print("VRAM不足のため、以降は1件ずつ分類します", flush=True)
        except Exception:
            traceback.print_exc()
        if not answers:
            torch.cuda.empty_cache()

    for i, obs, utts, prompt in pending:
        clip, group = results[i]
        try:
            text = answers[i] if i in answers else ask_models(models, [prompt])[0]
            try:
                answer = validated_answer(text, definitions, obs, utts)
            except ValueError:
                retry = prompt + "\n再回答。参照は提示されたIDのみ。理由は短句で、reactions配列を含む完全なJSONだけを返してください。"
                answer = validated_answer(ask_models(models, [retry])[0], definitions, obs, utts)
            rows[i] = answer_rows(answer, clip, group, definitions, obs, utts)
        except Exception as error:
            traceback.print_exc()
            rows[i] = [{**base_row(clip, group, definitions), "kind": "error", "error": str(error)}]
    return rows


#観察結果と発話から反応を記録する
def run_labels(models: dict, target: dict, progress):
    definitions = load_definitions()
    speaker = find_session_video(target["session_id"], "speaker")
    transcript_path = text_path(target["session_name"], speaker["original_name"])
    transcript = pd.read_csv(transcript_path)
    checkpoint = ClipCheckpoint(output_path(target), target,
                                [Path(__file__), DEFINITIONS_PATH, transcript_path, actions.output_path(target)])
    observed = json.loads(actions.output_path(target).read_text(encoding = "utf-8"))
    results = [(result, "labels") for result in observed["actions"]] + \
              [(result, "labels_extra") for result in observed["actions_extra"]]

    rows = []
    progress(0, len(results))
    # 明示的に有効化した場合のみ2件ずつ処理する
    batch = os.environ.get("AUDYSIS_LABEL_BATCH_SIZE") == "2"
    i = 0
    while i < len(results):
        size = 2 if batch and not models.get("single_only") else 1
        indices = range(i, min(i + size, len(results)))
        missing = [j for j in indices if str(j) not in checkpoint.items]
        fresh = iter(label_group(models, definitions, [results[j] for j in missing], transcript)) if missing else iter(())
        for j in indices:
            key = str(j)
            if key in checkpoint.items:
                clip_rows = checkpoint.items[key]
            else:
                clip_rows = next(fresh)
                if not any(row["kind"] == "error" for row in clip_rows):
                    checkpoint.save(key, clip_rows)
            rows += clip_rows
            progress(j + 1, len(results))
        i += size

    table = pd.DataFrame(rows, columns = LABEL_COLUMNS)
    with write_output(output_path(target)) as temp_path:
        table.to_csv(temp_path, index = False, encoding = "utf-8-sig")
    checkpoint.finish()
