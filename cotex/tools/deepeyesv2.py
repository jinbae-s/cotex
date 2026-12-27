# Modified for cotex: connected the DeepEyesV2 sandbox protocol to local training services.
# See LICENSE in the repository root for upstream terms.

"""Conda-local persistent Jupyter implementation of the native sandbox API."""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import queue
import random
import socket
import re
import threading
import time
import uuid

from fastapi import FastAPI
from jupyter_client import KernelManager
from jupyter_core.utils import ensure_event_loop
from pydantic import BaseModel, Field
import uvicorn

ROOT = Path(os.environ.get("COTEX_SANDBOX_DIR", "sandbox_runtime")).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
app = FastAPI()
kernels = {}
counts = {}


@app.get("/counts/{session}")
def get_counts(session: str):
    return counts[session]


registry_lock = threading.Lock()
kernel_port_lock = threading.Lock()


class Request(BaseModel):
    session_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")
    code: str
    timeout: float = 300


class Release(BaseModel):
    session_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")


def new_kernel():
    key = uuid.uuid4().hex
    work = ROOT / key
    work.mkdir()
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES="",
        IPYTHONDIR=str(work / "ipython"),
        MPLCONFIGDIR=str(work / "matplotlib"),
        JUPYTER_RUNTIME_DIR=str(work),
        TMPDIR=str(work),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    # Kernel-internal channels must never claim this task's model/tool ports.
    with kernel_port_lock:
        reservations = []
        assigned = {}
        for channel in ["shell_port", "iopub_port", "stdin_port", "control_port", "hb_port"]:
            for attempt in range(200):
                candidate = random.randint(20000, 28999)
                probe = socket.socket()
                try:
                    probe.bind(("127.0.0.1", candidate))
                except OSError:
                    probe.close()
                    continue
                reservations.append(probe)
                assigned[channel] = candidate
                break
            else:
                raise RuntimeError("No free internal kernel port in approved private range")
        manager = KernelManager(
            connection_file=str(work / "connection.json"), cache_ports=False, **assigned
        )
        manager.kernel_spec.argv = [
            os.sys.executable,
            "-m",
            "ipykernel_launcher",
            "-f",
            "{connection_file}",
        ]
        for probe in reservations:
            probe.close()
        manager.start_kernel(cwd=str(work), env=env)
        client = manager.client()
        client.start_channels()
        try:
            client.wait_for_ready(timeout=90)
        except BaseException:
            client.stop_channels()
            manager.shutdown_kernel(now=True)
            raise
    initialization = "%matplotlib inline\nimport os, sys\nfrom pathlib import Path\nfrom PIL import Image\nimport numpy as np\nimport matplotlib.pyplot as plt\nos.environ['CUDA_VISIBLE_DEVICES']=''\n"
    initialization += (
        f"sys.path.insert(0, {str(Path(__file__).resolve().parent / 'tool_client')!r})\n"
    )
    initialization += "import extra_tools, requests\\n".replace("\\n", "\n")
    initialization += f"""
def _install_tool_guard():
    import os, sys
    from pathlib import Path
    writable = Path({str(work)!r}).resolve()
    readable = (Path(sys.prefix).resolve(), writable,
                Path({str(Path(os.environ['DEEPEYES_IMAGE_ROOT']).resolve())!r}),
                Path({str(Path(os.environ['DEEPEYES_RESIZE_ROOT']).resolve())!r}),
                Path({str(Path(__file__).resolve().parent / 'tool_client')!r}), Path('/usr/share'), Path('/usr/lib'), Path('/lib'), Path('/lib64'),
                Path('/etc/fonts'), Path('/etc/ld.so.cache'), Path('/etc/localtime'))
    def guard(event, arguments):
        if event == 'open' and not isinstance(arguments[0], int):
            path = Path(os.fsdecode(arguments[0])).resolve()
            flags = arguments[2] if len(arguments) > 2 and isinstance(arguments[2], int) else 0
            writing = flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
            if writing and not path.is_relative_to(writable):
                raise PermissionError('Tool kernel writes are confined to its working directory')
            if not writing and not any(path == root or path.is_relative_to(root) for root in readable):
                raise PermissionError('Tool kernel cannot read training annotations or other host data')
        if event == 'socket.connect':
            address = arguments[1]
            if not (isinstance(address, tuple) and address[0] == '127.0.0.1' and address[1] in (31159, 31169, 32059)):
                raise PermissionError('Only approved local tool backend ports are accessible')
        if event in ('subprocess.Popen', 'os.system', 'os.exec', 'os.fork', 'os.posix_spawn', 'os.kill', 'os.killpg'):
            raise PermissionError('Tool kernel process and network access is restricted')
    sys.addaudithook(guard)
_install_tool_guard()
del _install_tool_guard
"""
    initialization += """
import extra_tools
def _count_tool(name,fn):
    def wrapper(*a,**kw):
        print('__cotex_called__'+name)
        return fn(*a,**kw)
    return wrapper
extra_tools.query_ocr=_count_tool('ocr',extra_tools.query_ocr)
if os.environ['DE2_ARM']!='ocr':
    extra_tools.query_detection=_count_tool('detection',extra_tools.query_detection)
else: del extra_tools.query_detection
if os.environ['DE2_ARM'] in ('depth','rl'):
    extra_tools.depth_at_points=_count_tool('depth',extra_tools.depth_at_points)
else: del extra_tools.depth_at_points
"""
    client.execute(initialization, silent=True)
    startup_errors = []
    while True:
        message = client.get_iopub_msg(timeout=30)
        if message["msg_type"] == "error":
            startup_errors.append(message["content"])
        if message["msg_type"] == "status" and message["content"]["execution_state"] == "idle":
            break
    if startup_errors:
        client.stop_channels()
        manager.shutdown_kernel(now=True)
        raise RuntimeError(startup_errors)
    return manager, client


@app.get("/health")
def health():
    return {"status": "ok", "sessions": len(kernels), "cuda_visible_devices": ""}


def execute_cell(startup, request):
    manager, client = startup.result()
    started = time.monotonic()
    stdout, stderr, images = [], [], []
    cell_error = False
    message_id = client.execute(request.code, stop_on_error=True)
    deadline = started + min(request.timeout, 300)
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Python execution exceeded 300-second limit")
            try:
                message = client.get_iopub_msg(timeout=min(remaining, 5))
            except queue.Empty:
                continue
            if message.get("parent_header", {}).get("msg_id") != message_id:
                continue
            content, kind = message["content"], message["msg_type"]
            if kind == "status" and content["execution_state"] == "idle":
                break
            if kind == "stream":
                (stderr if content["name"] == "stderr" else stdout).append(content["text"])
            elif kind in ["display_data", "execute_result"]:
                data = content.get("data", {})
                if "image/png" in data:
                    images.append(data["image/png"])
                elif kind == "execute_result" and "text/plain" in data:
                    stdout.append(data["text/plain"] + "\n")
            elif kind == "error":
                cell_error = True
                stderr.append("\n".join(content.get("traceback", [])))
    except TimeoutError as error:
        cell_error = True
        manager.interrupt_kernel()
        stderr.append(str(error))
    stats = counts.setdefault(request.session_id, dict(ocr=0, detection=0, depth=0))
    output = "".join(stdout)
    for name in stats:
        tag = "__cotex_called__" + name + "\n"
        stats[name] += output.count(tag)
        output = output.replace(tag, "")
    stdout = [output]
    result = {
        "status": "success",
        "cell_error": cell_error,
        "execution_time": time.monotonic() - started,
        "output": {
            "result": "",
            "stdout": "".join(stdout),
            "stderr": re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", "".join(stderr)),
            "images": images,
        },
    }
    audit = ROOT / "execution_audit" / request.session_id
    audit.mkdir(parents=True, exist_ok=True)
    (audit / f"{time.time_ns()}.json").write_text(
        json.dumps({"code": request.code, "result": result}) + "\n"
    )
    return result


@app.post("/jupyter_sandbox")
def execute(request: Request):
    with registry_lock:
        if request.session_id not in kernels:
            # Keep each kernel's creating thread alive and all ZMQ access on it.
            executor = ThreadPoolExecutor(max_workers=1)
            kernels[request.session_id] = (executor, executor.submit(new_kernel))
        executor, startup = kernels[request.session_id]
    return executor.submit(execute_cell, startup, request).result()


@app.post("/jupyter_sandbox/release")
def release(request: Release):
    with registry_lock:
        counts.pop(request.session_id, None)
        value = kernels.pop(request.session_id, None)
    if value:
        executor, startup = value

        def shutdown():
            try:
                if startup.exception() is None:
                    manager, client = startup.result()
                    try:
                        client.stop_channels()
                    finally:
                        manager.shutdown_kernel(now=True)
            finally:
                # Jupyter's synchronous API creates an event loop on this owner thread.
                # Close its selector and wakeup sockets before retiring the thread.
                loop = ensure_event_loop()
                try:
                    loop.run_until_complete(loop.shutdown_asyncgens())
                finally:
                    loop.close()
                    asyncio.set_event_loop(None)

        try:
            executor.submit(shutdown).result()
        finally:
            executor.shutdown(wait=True)
    return {"status": "released"}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=32801, workers=1)
