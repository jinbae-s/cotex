"""Apply the approved public observation format within this owned tool server."""

from pathlib import Path
import copy
import json
import re
import time
import uuid

from .response_format import compact, serialize


def install(manager_class, audit_root):
    original = manager_class.process_actions
    audit_root = Path(audit_root)
    audit_root.mkdir(parents=True, exist_ok=True)

    async def process(self, trajectory_ids, actions, extra_fields):
        observations, dones, valids = await original(self, trajectory_ids, actions, extra_fields)
        for index, (identity, action, fields) in enumerate(
            zip(trajectory_ids, actions, extra_fields)
        ):
            if fields.get("finish") or not valids[index]:
                continue
            calls = re.findall(r"<tool_call>(.*?)</tool_call>", action, re.S)
            if not calls:
                continue
            call = json.loads(calls[-1])
            tool = call.get("name")
            if tool not in ["ocr", "object_detection", "depth"]:
                continue
            raw = copy.deepcopy(observations[index])
            audit = audit_root / (str(time.time_ns()) + "_" + uuid.uuid4().hex + ".json")
            audit.write_text(
                json.dumps(
                    {
                        "trajectory_id": identity,
                        "action": action,
                        "raw_observation": raw,
                        "time": time.time(),
                    },
                    ensure_ascii=False,
                )
            )
            observation = json.loads(raw["obs"])
            if (
                tool == "object_detection"
                and call.get("arguments", {}).get("return_boxes") is False
                and "detections" not in observation
            ):
                # The backend deliberately omits boxes when the model suppresses them.
                public = {"image_size": observation["image_size"]}
            else:
                public = compact(tool, observation, "precision")
            observations[index] = {**raw, "obs": serialize(public)}
        return observations, dones, valids

    manager_class.process_actions = process
