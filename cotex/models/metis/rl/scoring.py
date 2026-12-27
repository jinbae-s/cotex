"""Pure scoring helpers; importing this module never loads a model or service."""

import json
import math
import re
import unicodedata


def final_generated_span(ids, generated_mask, attention_mask):
    """Return the final assistant run, excluding every observation/padding token.

    A response ending in a tool observation has no terminal assistant answer.
    Do not fall back to decoding the complete interleaved transcript.
    """
    if not (len(ids) == len(generated_mask) == len(attention_mask)):
        raise ValueError("response, generation mask, and attention lengths differ")
    attended = [i for i, a in enumerate(attention_mask) if int(a)]
    if not attended:
        return [], None
    end = attended[-1]
    if not int(generated_mask[end]):
        return [], None
    start = end
    while start > 0 and int(attention_mask[start - 1]) and int(generated_mask[start - 1]):
        start -= 1
    return list(ids[start : end + 1]), end


def answer_and_format(text, think_prefill=False):
    # Restore only an actually supplied assistant prefill, never tool text.
    if think_prefill:
        text = "<think>" + text
    tags = re.findall(r"<answer>(.*?)</answer>", text, re.S)
    valid = len(tags) == 1 and text.count("<answer>") == 1 and text.count("</answer>") == 1
    valid = valid and not text.rsplit("</answer>", 1)[-1].strip()
    valid = valid and all(
        text.count(a) == text.count(b)
        for a, b in [("<reason>", "</reason>"), ("<tool_call>", "</tool_call>")]
    )
    # A uniquely delimited answer remains usable even if reasoning tags are malformed.
    unambiguous = len(tags) == 1 and text.count("<answer>") == 1 and text.count("</answer>") == 1
    answer = tags[0].strip() if unambiguous else ""
    return answer, float(valid and bool(answer))


def normalize_ocr(text):
    return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())


def parse_bbox(value):
    if isinstance(value, str):
        matches = re.findall(
            r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
            value,
        )
        if len(matches) != 1:
            return None
        value = matches[0]
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        box = list(map(float, value))
    except (ValueError, TypeError):
        return None
    return (
        box if all(math.isfinite(x) for x in box) and box[2] > box[0] and box[3] > box[1] else None
    )


def iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def depth_choice(text):
    s = " ".join(str(text).split()).casefold().rstrip(".!")
    for label in ("A", "B"):
        phrases = [
            label,
            f"({label})",
            f"Point {label}",
            f"The answer is {label}",
            f"The answer is ({label})",
            f"{label} is farther",
            f"{label} is farther away",
            f"{label} is farther away from the camera",
            f"Point {label} is farther",
            f"Point {label} is farther away from the camera",
        ]
        if s in [p.casefold() for p in phrases]:
            return label
    return None


def score(tool, final_assistant, ground_truth, python_turns, think_prefill=False):
    """Original HDPO reward construction with task-specific correctness."""
    if isinstance(python_turns, bool) or not isinstance(python_turns, int) or python_turns < 0:
        raise ValueError("python_turns must count actual execution requests")
    answer, fmt = answer_and_format(final_assistant, think_prefill=think_prefill)
    overlap = 0.0
    if tool == "ocr":
        if not isinstance(ground_truth, str) or not ground_truth.strip():
            raise ValueError("OCR requires a nonempty text ground truth")
        correct = bool(answer and normalize_ocr(answer) == normalize_ocr(ground_truth))
    elif tool == "detection":
        gt = parse_bbox(ground_truth)
        if gt is None:
            raise ValueError("detection requires an explicit GT pixel xyxy bbox")
        pred = parse_bbox(answer) if answer else None
        overlap = iou(pred, gt) if pred else 0.0
        correct = bool(pred and overlap >= 0.5)
    elif tool == "depth":
        gt = depth_choice(ground_truth)
        if gt is None:
            raise ValueError("depth ground truth must be A or B")
        correct = bool(answer and depth_choice(answer) == gt)
    else:
        raise ValueError(f"unsupported tool: {tool}")
    return {
        "answer": answer,
        "accuracy": float(correct),
        "answer_score": float(correct),
        "format_score": fmt,
        "score": 0.9 * correct + 0.1 * fmt,
        "num_turns": python_turns,
        "IoU": overlap,
    }


def load_json_value(value):
    return json.loads(value) if isinstance(value, str) else value


def has_assistant_think_prefill(tokenizer, preceding_ids):
    prefix = tokenizer.decode(list(preceding_ids)[-48:], skip_special_tokens=False)
    return re.search(r"<\|im_start\|>assistant\n<think>\s*$", prefix) is not None
