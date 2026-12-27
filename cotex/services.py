"""Run a single service in the foreground. Device placement belongs to the caller."""

import os
import subprocess
import sys
import tempfile
from .cli import ROOT, require


def start(a):
    tools = a.assets.resolve() / "tools"
    (a.work / "audit").mkdir(exist_ok=True)
    metis = a.model == "metis"
    port = {
        "ocr": 32019 if metis else 31159,
        "detection": 32029 if metis else 31169,
        "depth": 32059,
    }
    module = a.service if a.service != "gateway" else a.model
    args = [sys.executable, "-m", f"cotex.tools.{module}"]
    env = dict(
        os.environ,
        COTEX_TOOL_ROOT=str(a.work),
        COTEX_TOOLS=str(tools),
        COTEX_RUN=str(a.output.resolve()),
        COTEX_ASSETS=str(a.assets.resolve()),
    )
    imports = [str(ROOT.parent)]
    if a.service == "ocr":
        repo = tools / "SVTRv2"
        config = require(repo / "configs/rec/svtrv2/svtrv2_smtr_gtc_rctc_infer.yml")
        args += [
            "--repo",
            str(repo),
            "--config",
            str(config),
            "--checkpoint",
            str(require(tools / "ocr-best.pth")),
            "--port",
            str(port["ocr"]),
        ]
    elif a.service == "detection":
        env.update(
            COTEX_DETECTOR=str(require(tools / "grounding-dino-base/config.json").parent),
            COTEX_TOOL_PORT=str(port["detection"]),
        )
    elif a.service == "depth":
        require(tools / "upstream_v1/depth_anything/dpt.py")
        require(tools / "depth_weights/config.json")
        require(tools / "depth_weights/pytorch_model.bin")
    elif metis:
        (a.work / "runtime/sessions").mkdir(exist_ok=True, parents=True)
        env["COTEX_RAY_DIR"] = tempfile.mkdtemp(prefix="cotex-ray-")
        args.append(a.prompt_stage)
    else:
        if not a.image_root.is_dir():
            raise FileNotFoundError(a.image_root)
        env.update(
            DE2_ARM=a.prompt_stage,
            COTEX_SANDBOX_DIR=str(a.work / "sessions"),
            DEEPEYES_IMAGE_ROOT=str(a.image_root),
            DEEPEYES_RESIZE_ROOT=str(a.image_root),
            OCR_SERVER_URL=f"http://127.0.0.1:{port['ocr']}/v1/recognize",
            GROUNDING_DINO_SERVER_URL=f"http://127.0.0.1:{port['detection']}/v1/detect",
        )
    if os.environ.get("PYTHONPATH"):
        imports.append(os.environ["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(imports)
    subprocess.run(args, env=env, cwd=a.work, check=True)
