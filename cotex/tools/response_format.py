"""One compact observation contract for SFT, demonstrations, and the runtime."""

from decimal import Decimal, ROUND_HALF_UP
import json
import math
import re


def integer(value):
    assert math.isfinite(float(value))
    return int(Decimal(str(value)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def score(value):
    assert 0 <= float(value) <= 1
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def compact(tool, observation, tie_policy=None):
    if tool == "ocr":
        return {"text": observation["text"], "score": score(observation["score"])}
    if tool == "object_detection":
        detections = []
        for candidate in observation["detections"]:
            if float(candidate["score"]) < 0.35:
                continue
            raw_box = candidate["bbox"]
            box = [
                math.floor(raw_box[0]),
                math.floor(raw_box[1]),
                math.ceil(raw_box[2]),
                math.ceil(raw_box[3]),
            ]
            assert len(box) == 4 and box[2] >= box[0] and box[3] >= box[1]
            detections.append(
                {"id": int(candidate["id"]), "bbox": box, "score": score(candidate["score"])}
            )
        return {
            "image_size": [integer(value) for value in observation["image_size"]],
            "detections": detections,
        }
    if tool == "depth":
        original = observation["inverse_depth"]
        values = {name: integer(value) for name, value in original.items()}
        result = {"inverse_depth": values}
        unequal_raw_tie = len(set(original.values())) > 1 and len(set(values.values())) < len(
            values
        )
        if unequal_raw_tie:
            assert tie_policy in ["precision", "order"], "Depth integer-tie choice is pending"
            if tie_policy == "precision":
                result["inverse_depth"] = {
                    name: float(
                        Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                    )
                    for name, value in original.items()
                }
            else:
                result["near_to_far"] = sorted(original, key=original.get, reverse=True)
        return result
    raise ValueError("Unsupported compact observation tool " + tool)


def serialize(observation):
    text = json.dumps(observation, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    text = re.sub(
        r'("score":)(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)',
        lambda match: match.group(1) + format(Decimal(match.group(2)), ".2f"),
        text,
    )
    assert json.loads(text) == observation
    return text
