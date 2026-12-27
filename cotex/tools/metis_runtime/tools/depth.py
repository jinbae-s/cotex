# Copyright 2026 Accio Team, Alibaba Group
# Modified for cotex: adapted the Metis tool runtime for local training.
# See LICENSE in the repository root for upstream terms.

from __future__ import annotations

import json
import math
import os

import regex as re
import requests

from .base import BaseTool, register_tool


@register_tool
class DepthTool(BaseTool):
    """Measure named pixel locations through the existing DepthAnything backend."""

    tool_type = "depth"

    def get_usage_inst(self):
        return (
            "Measure relative inverse depth at named [x,y] pixel coordinates of an available image."
        )

    def parse_action(self, action):
        try:
            call = json.loads(re.findall(r"<tool_call>(.*?)</tool_call>", action, re.S)[-1])
            assert call["name"] == "depth"
            arguments = call["arguments"]
            image_index = arguments.get("image_index", 1)
            assert type(image_index) is int and image_index >= 1
            points = arguments["points"]
            assert isinstance(points, dict) and 1 <= len(points) <= 32
            for label, xy in points.items():
                assert isinstance(label, str) and label
                assert isinstance(xy, (list, tuple)) and len(xy) == 2
                assert all(
                    type(value) in (int, float) and math.isfinite(value) and value >= 0
                    for value in xy
                )
            return {"image_index": image_index, "points": points}, True
        except (AssertionError, KeyError, TypeError, ValueError, IndexError):
            return None, False

    def conduct_action(self, trajectory_id, action, extra_field):
        parsed, valid = self.parse_action(action)
        env = self.load_env(trajectory_id)
        observation = {
            "obs": "Invalid depth call.",
            "image": [],
            "metrics": {"depth_success": False},
        }
        if valid:
            try:
                images = (extra_field or {}).get("images") or []
                index = parsed["image_index"]
                if index > len(images):
                    raise ValueError(
                        f"image_index={index} is unavailable; received {len(images)} image(s)."
                    )
                image = images[index - 1]
                if image.startswith("data:"):
                    image = image.split(",", 1)[1]
                response = requests.post(
                    os.environ.get("DEPTH_SERVER_URL", "http://127.0.0.1:31759/depth_at_points"),
                    json={
                        "image_png_base64": image,
                        "points": parsed["points"],
                        "context": trajectory_id,
                    },
                    timeout=float(os.environ.get("DEPTH_TIMEOUT", "300")),
                )
                response.raise_for_status()
                result = response.json()
                assert set(result["inverse_depth"]) == set(parsed["points"])
                assert all(math.isfinite(value) for value in result["inverse_depth"].values())
                assert result["larger_is_closer"] is True
                observation = {
                    "obs": json.dumps(result, ensure_ascii=False, separators=(",", ":")),
                    "image": [],
                    "metrics": {"depth_success": True, "depth_points": len(parsed["points"])},
                }
            except Exception as error:
                valid = False
                observation["obs"] = f"Depth failed: {type(error).__name__}: {error}"
        self.update_env(trajectory_id, env, parsed, valid, extra_field, observation)
        self.save_env(trajectory_id, env)
        return observation, False, valid
