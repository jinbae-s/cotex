# Copyright 2026 Accio Team, Alibaba Group
# Modified for cotex: connected the Metis tool manager to local training services.
# See LICENSE in the repository root for upstream terms.

"""Run the native Metis tools in a private Ray instance and audit responses."""

import asyncio
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path.cwd()
os.environ["CUDA_VISIBLE_DEVICES"] = ""
stage = sys.argv[1]
assert stage in ["ocr", "detection", "depth"]
os.environ.update(
    RAY_ADDRESS="local",
    METIS_SESSION_DIR=str(ROOT / "runtime/sessions"),
    OCR_SERVER_URL="http://127.0.0.1:32019/v1/recognize",
    GROUNDING_DINO_SERVER_URL="http://127.0.0.1:32029/v1/detect",
    DEPTH_SERVER_URL="http://127.0.0.1:32059/depth_at_points",
)
import ray

ray.init(
    address="local",
    namespace="cotex-metis",
    include_dashboard=False,
    num_cpus=16,
    num_gpus=0,
    object_store_memory=1024**3,
    _temp_dir=os.environ["COTEX_RAY_DIR"],
)

# The native executor retains its image/state behavior. Protect answer-bearing
# datasets and credentials in the isolated notebook processes.
from .metis_runtime.tools import metis_code

original_execute = metis_code.call_python_script_with_ipython
guard = """
if '_metis_guard_installed' not in globals():
    import builtins as _guard_builtins, io as _guard_io, os as _guard_os
    _guard_open = _guard_builtins.open
    _guard_io_open = _guard_io.open
    _guard_os_open = _guard_os.open
    _guard_allowed = _guard_os.path.realpath(ALLOWED_SESSION)
    _guard_denied = [_guard_os.path.realpath(prefix) for prefix in DENIED_ROOTS]
    def _guard_check(path):
        if isinstance(path, (str, bytes, _guard_os.PathLike)):
            resolved = _guard_os.path.realpath(_guard_os.fsdecode(path))
            if resolved == _guard_allowed or resolved.startswith(_guard_allowed + '/'):
                return
            if any(resolved == prefix or resolved.startswith(prefix + '/') for prefix in _guard_denied):
                raise PermissionError('Training source/answer files are outside the notebook read scope')
    def _protected_open(path, *args, **kwargs):
        _guard_check(path)
        return _guard_open(path, *args, **kwargs)
    def _protected_io_open(path, *args, **kwargs):
        _guard_check(path)
        return _guard_io_open(path, *args, **kwargs)
    def _protected_os_open(path, *args, **kwargs):
        _guard_check(path)
        return _guard_os_open(path, *args, **kwargs)
    _guard_builtins.open = _protected_open
    globals()['open'] = _protected_open
    _guard_io.open = _protected_io_open
    _guard_os.open = _protected_os_open
    _metis_guard_installed = True
""".replace(
    "ALLOWED_SESSION", repr(str(ROOT / "runtime/sessions"))
).replace(
    "DENIED_ROOTS", repr([str(Path.home()), os.environ["COTEX_ASSETS"], os.environ["COTEX_RUN"]])
)


def execute_guarded(*args, **kwargs):
    if "script" in kwargs:
        kwargs["script"] = guard + "\n" + kwargs["script"]
    else:
        args = list(args)
        args[1] = guard + "\n" + args[1]
    return original_execute(*args, **kwargs)


metis_code.call_python_script_with_ipython = execute_guarded
from .metis_runtime.tools.object_detection import ObjectDetectionTool

original_parse_detection = ObjectDetectionTool.parse_action


def parse_selected_detector(self, action):
    try:
        import re

        call = json.loads(re.findall(r"<tool_call>(.*?)</tool_call>", action, re.S)[-1])
        if call.get("name") != "object_detection":
            return None, False
        arguments = call["arguments"]
        arguments.setdefault("backend", "grounding_dino")
        arguments["confidence_threshold"] = 0.35
        if arguments["backend"] != "grounding_dino":
            return None, False
        return original_parse_detection(self, "<tool_call>" + json.dumps(call) + "</tool_call>")
    except (ValueError, KeyError, TypeError, IndexError):
        return None, False


ObjectDetectionTool.parse_action = parse_selected_detector
from .metis_runtime.tool_server import main, AsyncToolManager

original_process_actions = AsyncToolManager.process_actions


async def process_actions_with_release(self, trajectory_ids, actions, extra_fields):
    result = await original_process_actions(self, trajectory_ids, actions, extra_fields)
    for trajectory_id, fields in zip(trajectory_ids, extra_fields):
        if not fields.get("finish", False):
            continue
        python_tool = self.tools.get("metis_code")
        if python_tool is not None and python_tool.has_env(trajectory_id):
            await asyncio.to_thread(metis_code.remove_kernel, trajectory_id)
        for tool in self.tools.values():
            tool.env_cache.pop(trajectory_id, None)
        with (ROOT / "audit/finished_trajectory_releases.jsonl").open("a") as stream:
            stream.write(
                json.dumps({"trajectory_id": trajectory_id, "time": time.time()}) + chr(10)
            )
    return result


AsyncToolManager.process_actions = process_actions_with_release
from .compact_runtime import install as install_compact_responses

install_compact_responses(AsyncToolManager, ROOT / "audit/full_tool_responses")
try:
    tool_types = {
        "ocr": "ocr,metis_code",
        "detection": "ocr,object_detection,metis_code",
        "depth": "ocr,object_detection,depth,metis_code",
    }
    main(
        tool_type=tool_types[stage],
        host="127.0.0.1",
        port=37841,
        workers_per_tool=16,
        max_concurrent_requests=16,
        thread_pool_size=32,
        use_ray=False,
    )
finally:
    ray.shutdown()
    ray_logs = Path(os.environ["COTEX_RAY_DIR"]) / "session_latest/logs"
    if ray_logs.exists():
        shutil.copytree(
            ray_logs,
            ROOT / "runtime/ray_logs" / (stage + "_" + str(os.getpid())),
            dirs_exist_ok=True,
        )
    (ROOT / "audit/tool_server_released.json").write_text(
        json.dumps({"pid": os.getpid(), "time": time.time()})
    )
