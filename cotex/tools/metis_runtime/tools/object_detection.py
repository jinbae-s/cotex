# Copyright 2026 Accio Team, Alibaba Group
# Modified for cotex: adapted the Metis tool runtime for local training.
# See LICENSE in the repository root for upstream terms.

from __future__ import annotations

import json
import logging
import os
from typing import Any

import requests
import regex as re

from .base import BaseTool, register_tool


logger = logging.getLogger(__name__)


@register_tool
class ObjectDetectionTool(BaseTool):
    """Detector-independent VERL tool backed by a local HTTP inference service."""

    tool_type = "object_detection"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.server_url = os.environ.get(
            "OBJECT_DETECTION_SERVER_URL", "http://127.0.0.1:30600/v1/detect"
        )
        self.timeout = float(os.environ.get("OBJECT_DETECTION_TIMEOUT", "300"))
        self.default_confidence = float(
            os.environ.get("OBJECT_DETECTION_DEFAULT_CONFIDENCE", "0.05")
        )
        locked_confidence = os.environ.get("OBJECT_DETECTION_LOCK_CONFIDENCE")
        self.locked_confidence = (
            float(locked_confidence) if locked_confidence not in {None, ""} else None
        )

    def get_usage_inst(self) -> str:
        return (
            "Detect and count objects in an input image through a model-independent "
            "object-detection service."
        )

    def parse_action(self, action: str) -> tuple[dict[str, Any] | None, bool]:
        try:
            matches = re.findall(r"<tool_call>(.*?)</tool_call>", action, re.DOTALL)
            if not matches:
                return None, False
            call = json.loads(matches[-1].strip())
            if call.get("name") != "object_detection":
                return None, False
            arguments = call.get("arguments", {})
            if not isinstance(arguments, dict):
                return None, False
            if arguments.get("backend") == "grounding_dino":
                return self._parse_grounding(arguments)
            image_index = int(arguments.get("image_index", 1))
            confidence = float(arguments.get("confidence_threshold", self.default_confidence))
            if self.locked_confidence is not None:
                confidence = self.locked_confidence
            max_detections = int(arguments.get("max_detections", 400))
            if image_index < 1 or not 0.0 <= confidence <= 1.0:
                return None, False
            if not 1 <= max_detections <= 5000:
                return None, False
            class_filter = arguments.get("class_filter")
            if class_filter is not None and not (
                isinstance(class_filter, list)
                and all(isinstance(value, str) for value in class_filter)
            ):
                return None, False
            return {
                "image_index": image_index,
                "confidence_threshold": confidence,
                "max_detections": max_detections,
                "class_filter": class_filter,
                "return_image": bool(arguments.get("return_image", False)),
                "return_boxes": bool(arguments.get("return_boxes", False)),
            }, True
        except (ValueError, TypeError, json.JSONDecodeError):
            return None, False

    def conduct_action(
        self, trajectory_id: str, action: str, extra_field: dict[str, Any]
    ) -> tuple[dict[str, Any], bool, bool]:
        parsed, is_valid = self.parse_action(action)
        env = self.load_env(trajectory_id)
        done = False
        if not is_valid or parsed is None:
            observation = {
                "obs": "Invalid object_detection call.",
                "image": [],
                "metrics": {"object_detection_success": False},
            }
            self.update_env(trajectory_id, env, parsed, False, extra_field, observation)
            self.save_env(trajectory_id, env)
            return observation, done, False

        if parsed.get("backend") == "grounding_dino":
            return self._conduct_grounding(trajectory_id, parsed, extra_field, env)

        images = (extra_field or {}).get("images") or []
        image_index = parsed["image_index"]
        if image_index > len(images):
            observation = {
                "obs": f"image_index={image_index} is unavailable; received {len(images)} image(s).",
                "image": [],
                "metrics": {"object_detection_success": False},
            }
            self.update_env(trajectory_id, env, parsed, True, extra_field, observation)
            self.save_env(trajectory_id, env)
            return observation, done, False

        payload = {
            "image": images[image_index - 1],
            "confidence_threshold": parsed["confidence_threshold"],
            "max_detections": parsed["max_detections"],
            "class_filter": parsed["class_filter"],
            "return_visualization": parsed["return_image"],
            "return_boxes": parsed["return_boxes"],
        }
        try:
            response = requests.post(self.server_url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            result = response.json()
            summary = {
                "count": int(result["count"]),
                "label_counts": result.get("label_counts", {}),
                "backend": result.get("backend"),
                "model": result.get("model"),
                "confidence_threshold": parsed["confidence_threshold"],
            }
            if parsed["return_boxes"]:
                summary["detections"] = result.get("detections", [])
            returned_images = []
            if parsed["return_image"] and result.get("visualization"):
                returned_images.append(result["visualization"])
            observation = {
                "obs": json.dumps(summary, ensure_ascii=False, separators=(",", ":")),
                "image": returned_images,
                "metrics": {
                    "object_detection_success": True,
                    "object_count": int(result["count"]),
                    "detector_backend": result.get("backend"),
                    "detector_latency_ms": float(result.get("latency_ms", 0.0)),
                },
            }
            valid = True
        except Exception as exc:
            logger.warning("Object detection failed for %s: %s", trajectory_id, exc)
            observation = {
                "obs": f"Object detection failed: {type(exc).__name__}: {exc}",
                "image": [],
                "metrics": {"object_detection_success": False},
            }
            valid = False

        self.update_env(trajectory_id, env, parsed, True, extra_field, observation)
        self.save_env(trajectory_id, env)
        return observation, done, valid

    def _parse_grounding(self, arguments):
        image_index = arguments.get("image_index", 1)
        categories = arguments.get("class_filter")
        if type(image_index) is not int or image_index < 1:
            return None, False
        if (
            not isinstance(categories, list)
            or len(categories) != 1
            or not isinstance(categories[0], str)
            or not categories[0].strip()
        ):
            return None, False
        if arguments.get("confidence_threshold", 0.35) != 0.35:
            return None, False
        return {
            "backend": "grounding_dino",
            "image_index": image_index,
            "class_filter": categories,
            "confidence_threshold": 0.35,
            "return_boxes": bool(arguments.get("return_boxes", True)),
        }, True

    def _conduct_grounding(self, trajectory_id, parsed, extra_field, env):
        observation = {"obs": "", "image": [], "metrics": {"object_detection_success": False}}
        valid = False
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
                os.environ.get("GROUNDING_DINO_SERVER_URL", "http://127.0.0.1:31729/v1/detect"),
                json={"image": image, "class_name": parsed["class_filter"][0]},
                timeout=self.timeout,
            )
            response.raise_for_status()
            result = response.json()
            assert result["backend"] == "grounding_dino" and isinstance(result["detections"], list)
            counts = {}
            for item in result["detections"]:
                counts[item["class_name"]] = counts.get(item["class_name"], 0) + 1
            summary = {**result, "count": len(result["detections"]), "label_counts": counts}
            if not parsed["return_boxes"]:
                summary.pop("detections")
            observation = {
                "obs": json.dumps(summary, ensure_ascii=False, separators=(",", ":")),
                "image": [],
                "metrics": {
                    "object_detection_success": True,
                    "detector_backend": "grounding_dino",
                    "object_count": len(result["detections"]),
                },
            }
            valid = True
        except Exception as error:
            observation["obs"] = f"Object detection failed: {type(error).__name__}: {error}"
        self.update_env(trajectory_id, env, parsed, valid, extra_field, observation)
        self.save_env(trajectory_id, env)
        return observation, False, valid
