# Copyright 2026 Accio Team, Alibaba Group
# Modified for cotex: adapted the Metis tool runtime for local training.
# See LICENSE in the repository root for upstream terms.

from __future__ import annotations

import json
import logging
import os
from typing import Any

import regex as re
import requests

from .base import BaseTool, register_tool


logger = logging.getLogger(__name__)


@register_tool
class OCRTool(BaseTool):
    """Recognize text in a model-selected crop through an external OCR service."""

    tool_type = "ocr"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.server_url = os.environ.get("OCR_SERVER_URL", "http://127.0.0.1:30700/v1/recognize")
        self.timeout = float(os.environ.get("OCR_TIMEOUT", "300"))

    def get_usage_inst(self) -> str:
        return "Recognize text from a tightly cropped image returned by an earlier image tool call."

    def parse_action(self, action: str) -> tuple[dict[str, int] | None, bool]:
        try:
            matches = re.findall(r"<tool_call>(.*?)</tool_call>", action, re.DOTALL)
            if not matches:
                return None, False
            call = json.loads(matches[-1].strip())
            if call.get("name") != "ocr":
                return None, False
            arguments = call.get("arguments", {})
            if not isinstance(arguments, dict):
                return None, False
            image_index = int(arguments.get("image_index", 0))
            if image_index < 1:
                return None, False
            return {"image_index": image_index}, True
        except (ValueError, TypeError, json.JSONDecodeError):
            return None, False

    def conduct_action(
        self, trajectory_id: str, action: str, extra_field: dict[str, Any]
    ) -> tuple[dict[str, Any], bool, bool]:
        parsed, is_valid = self.parse_action(action)
        env = self.load_env(trajectory_id)
        if not is_valid or parsed is None:
            observation = {
                "obs": "Invalid OCR call.",
                "image": [],
                "metrics": {"ocr_success": False},
            }
            self.update_env(trajectory_id, env, parsed, False, extra_field, observation)
            self.save_env(trajectory_id, env)
            return observation, False, False

        images = (extra_field or {}).get("images") or []
        image_index = parsed["image_index"]
        if image_index > len(images):
            observation = {
                "obs": f"image_index={image_index} is unavailable; received {len(images)} image(s).",
                "image": [],
                "metrics": {"ocr_success": False},
            }
            self.update_env(trajectory_id, env, parsed, True, extra_field, observation)
            self.save_env(trajectory_id, env)
            return observation, False, False

        try:
            response = requests.post(
                self.server_url, json={"image": images[image_index - 1]}, timeout=self.timeout
            )
            response.raise_for_status()
            result = response.json()
            summary = {
                "text": result["text"],
                "score": result["score"],
                "backend": result.get("backend"),
                "model": result.get("model"),
            }
            observation = {
                "obs": json.dumps(summary, ensure_ascii=False, separators=(",", ":")),
                "image": [],
                "metrics": {
                    "ocr_success": True,
                    "ocr_score": float(result["score"]),
                    "ocr_latency_ms": float(result.get("latency_ms", 0.0)),
                },
            }
            valid = True
        except Exception as exc:
            logger.warning("OCR failed for %s: %s", trajectory_id, exc)
            observation = {
                "obs": f"OCR failed: {type(exc).__name__}: {exc}",
                "image": [],
                "metrics": {"ocr_success": False},
            }
            valid = False

        self.update_env(trajectory_id, env, parsed, True, extra_field, observation)
        self.save_env(trajectory_id, env)
        return observation, False, valid
