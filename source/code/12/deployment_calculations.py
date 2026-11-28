"""第 12 篇离线核验：证据门控、指标、抽帧、成本与数字人延迟。

所有数值例子都是教学假设，不调用网络、不下载模型，也不代表厂商实测。
"""

from __future__ import annotations

import json
import math
from typing import Sequence


def word_error_rate(reference: Sequence[str], hypothesis: Sequence[str]) -> dict[str, float | int]:
    """按给定分词结果计算 WER = (替换+删除+插入) / 参考词数。"""

    if not reference:
        raise ValueError("参考转写不能为空")
    previous = list(range(len(hypothesis) + 1))
    for row, reference_word in enumerate(reference, 1):
        current = [row]
        for column, hypothesis_word in enumerate(hypothesis, 1):
            substitution = previous[column - 1] + (reference_word != hypothesis_word)
            deletion = previous[column] + 1
            insertion = current[column - 1] + 1
            current.append(min(substitution, deletion, insertion))
        previous = current
    errors = previous[-1]
    return {"errors": errors, "reference_words": len(reference), "wer": errors / len(reference)}


def repair_draft(photo: str | None, transcript: str | None) -> dict[str, object]:
    """固定规则示例：证据缺失或冲突时，不生成可提交工单。"""

    if photo is None or transcript is None:
        return {
            "status": "missing_input",
            "draft": None,
            "ticket_created": False,
            "reason": "照片或用户描述缺失",
        }
    if photo == "unreadable":
        return {
            "status": "needs_confirmation",
            "draft": None,
            "ticket_created": False,
            "reason": "照片中的指示灯无法辨认，请补拍",
        }
    colors = {"left_red_steady": "红灯", "left_green_steady": "绿灯"}
    if photo not in colors:
        raise ValueError("未知照片观察值")
    if any(other in transcript and other != colors[photo] for other in ("红灯", "黄灯", "绿灯")):
        return {
            "status": "needs_confirmation",
            "draft": None,
            "ticket_created": False,
            "reason": "照片与口述灯色冲突，需用户确认",
        }
    return {
        "status": "ready_for_user_confirmation",
        "draft": {
            "visible_observation": f"左侧{colors[photo]}常亮",
            "user_report_time": "昨晚20:00（用户口述）",
            "device_id": None,
            "pending_items": ["设备编号", "是否发生过断电"],
            "evidence": ["photo:left_lamp", "audio:user_report"],
        },
        "ticket_created": False,
        "reason": "草稿需用户确认；设备编号未知",
    }


def image_token_example(
    width: int = 1536,
    height: int = 1024,
    grid: int = 512,
    tokens_per_tile: int = 170,
    base_tokens: int = 85,
    text_and_output_tokens: int = 300,
) -> dict[str, int]:
    values = (width, height, grid, tokens_per_tile, base_tokens, text_and_output_tokens)
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in values):
        raise ValueError("所有参数必须是正整数")
    tiles_x = math.ceil(width / grid)
    tiles_y = math.ceil(height / grid)
    tiles = tiles_x * tiles_y
    image_tokens = base_tokens + tiles * tokens_per_tile
    return {
        "width": width,
        "height": height,
        "tiles_x": tiles_x,
        "tiles_y": tiles_y,
        "tiles": tiles,
        "image_tokens": image_tokens,
        "text_and_output_tokens": text_and_output_tokens,
        "total_tokens": image_tokens + text_and_output_tokens,
    }


def monthly_image_cost(
    images_per_day: int,
    days: int = 30,
    usd_per_million_tokens: float = 2.5,
) -> dict[str, int | float]:
    per_image = image_token_example()["total_tokens"]
    monthly_tokens = images_per_day * days * per_image
    return {
        "images_per_day": images_per_day,
        "days": days,
        "tokens_per_image": per_image,
        "monthly_tokens": monthly_tokens,
        "monthly_usd": monthly_tokens / 1_000_000 * usd_per_million_tokens,
    }


def sample_event(
    duration: float = 60.0,
    interval: float = 10.0,
    event_start: float = 15.0,
    event_end: float = 15.9,
) -> dict[str, float | bool | list[float]]:
    if duration <= 0 or interval <= 0 or not 0 <= event_start <= event_end < duration:
        raise ValueError("时长与间隔为正，事件区间必须落在视频内")
    count = math.ceil(duration / interval)
    times = [float(round(index * interval, 10)) for index in range(count)]
    hits = [value for value in times if event_start <= value <= event_end]
    return {
        "sample_times": times,
        "event_start": event_start,
        "event_end": event_end,
        "hit_times": hits,
        "event_covered": bool(hits),
    }


def video_token_formula(frames: int, tokens_per_frame: int, fixed_text_tokens: int) -> int:
    """按帧独立计价且无折扣时的简化公式：固定文本 + 帧数 × 每帧 Token。"""

    if frames < 0 or tokens_per_frame <= 0 or fixed_text_tokens < 0:
        raise ValueError("帧数非负，每帧 Token 为正，固定文本 Token 非负")
    return fixed_text_tokens + frames * tokens_per_frame


def classification_metrics(tp: int, fp: int, fn: int, tn: int) -> dict[str, int | float]:
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0
           for value in (tp, fp, fn, tn)):
        raise ValueError("混淆矩阵计数必须是非负整数")
    positives = tp + fn
    negatives = fp + tn
    flagged = tp + fp
    if positives == 0 or negatives == 0 or flagged == 0:
        raise ValueError("本示例要求正类、负类和报警数均不为零")
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "total": positives + negatives,
        "flagged": flagged,
        "recall": tp / positives,
        "precision": tp / flagged,
        "specificity": tn / negatives,
        "false_positive_rate": fp / negatives,
    }


def document_metrics(
    documents: int = 100,
    fields_per_document: int = 10,
    correct_fields: int = 990,
    fully_correct_documents: int = 90,
) -> dict[str, int | float]:
    if documents <= 0 or fields_per_document <= 0:
        raise ValueError("文档数和每份字段数必须为正")
    total_fields = documents * fields_per_document
    if not 0 <= correct_fields <= total_fields or not 0 <= fully_correct_documents <= documents:
        raise ValueError("正确字段数或全对文档数超出范围")
    incorrect_documents = documents - fully_correct_documents
    incorrect_fields = total_fields - correct_fields
    if not incorrect_documents <= incorrect_fields <= incorrect_documents * fields_per_document:
        raise ValueError("错误字段数与非全对文档数不相容")
    return {
        "documents": documents,
        "fields_per_document": fields_per_document,
        "total_fields": total_fields,
        "correct_fields": correct_fields,
        "field_accuracy": correct_fields / total_fields,
        "fully_correct_documents": fully_correct_documents,
        "document_exact_accuracy": fully_correct_documents / documents,
    }


def latency_profile() -> dict[str, object]:
    """刻意串行的教学链路，用来说明 TTFT 不等于首音或首帧延迟。"""

    stages = [
        ("请求上传", 0.2),
        ("服务排队", 0.3),
        ("LLM 首个文本 Token", 0.4),
        ("TTS 首段音频", 0.2),
        ("音频传输", 0.1),
        ("音频播放缓冲", 0.2),
        ("首帧口型渲染", 0.3),
        ("视频传输", 0.1),
        ("视频播放缓冲", 0.2),
    ]
    elapsed = 0.0
    timeline: list[dict[str, float | str]] = []
    for name, duration in stages:
        elapsed = round(elapsed + duration, 10)
        timeline.append({"stage": name, "duration_seconds": duration, "end_seconds": elapsed})
    return {
        "timeline": timeline,
        "ttft_seconds": timeline[2]["end_seconds"],
        "first_audible_seconds": timeline[5]["end_seconds"],
        "first_visible_mouth_seconds": timeline[-1]["end_seconds"],
        "note": "教学假设刻意串行；真实系统可能并行，必须实测重叠与排队",
    }


def talking_head_unit_cost(
    finished_minutes: float = 5.0,
    machine_minutes: float = 20.0,
    machine_cost_per_minute: float = 0.5,
    editing_minutes: float = 30.0,
    editing_cost_per_minute: float = 1.0,
    license_cost: float = 5.0,
) -> dict[str, float]:
    values = (finished_minutes, machine_minutes, machine_cost_per_minute,
              editing_minutes, editing_cost_per_minute, license_cost)
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("成本参数必须为非负有限数值")
    if finished_minutes == 0:
        raise ValueError("成片分钟数不能为零")
    machine_cost = machine_minutes * machine_cost_per_minute
    editing_cost = editing_minutes * editing_cost_per_minute
    total = machine_cost + editing_cost + license_cost
    return {
        "machine_cost": machine_cost,
        "editing_cost": editing_cost,
        "license_cost": license_cost,
        "total_cost": total,
        "cost_per_finished_minute": total / finished_minutes,
    }


def accepted_unit_cost(
    monthly_usd: float,
    accepted_results: int,
) -> float:
    if monthly_usd < 0 or accepted_results <= 0:
        raise ValueError("月成本非负，有效结果数必须为正")
    return monthly_usd / accepted_results


def main() -> None:
    costs = [monthly_image_cost(count) for count in (100, 1000, 10000)]
    accepted = 10_000 * 30 * 70 // 100
    output = {
        "wer_example": word_error_rate(
            ["昨晚", "八点", "红灯", "一直", "闪"],
            ["昨晚", "八点", "黄灯", "一直", "闪"],
        ),
        "repair_clear": repair_draft("left_red_steady", "昨晚八点开始，红灯一直闪"),
        "repair_missing": repair_draft(None, "昨晚八点开始，红灯一直闪"),
        "repair_conflict": repair_draft("left_red_steady", "照片里是黄灯"),
        "image_tokens": image_token_example(),
        "monthly_costs": costs,
        "video_sampling_10s": sample_event(interval=10),
        "video_sampling_5s": sample_event(interval=5),
        "video_tokens_6_vs_12_frames": [video_token_formula(6, 100, 50), video_token_formula(12, 100, 50)],
        "moderation_metrics": classification_metrics(tp=180, fp=40, fn=20, tn=760),
        "document_metrics": document_metrics(),
        "accepted_results": accepted,
        "cost_per_accepted_document": accepted_unit_cost(costs[-1]["monthly_usd"], accepted),
        "latency": latency_profile(),
        "talking_head_cost": talking_head_unit_cost(),
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
