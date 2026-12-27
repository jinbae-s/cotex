"""Public commands. Model-specific math, rollout and prompt handling stay in the backends."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
STAGES = ("ocr", "detection", "depth")
MODELS = ("metis", "deepeyesv2")
DEFAULT_TOOLS = {
    "metis": "http://127.0.0.1:37841/get_observation",
    "deepeyesv2": "http://127.0.0.1:32801/jupyter_sandbox",
}


def parser():
    cli = argparse.ArgumentParser(
        prog="cotex", description="Train visual tool adapters with SFT and HDPO"
    )
    sub = cli.add_subparsers(dest="action", required=True)
    for name, description in [
        ("sft", "Train one tool or all three stages in order"),
        ("rl", "Train the mixed 330-question policy on eight GPUs"),
        ("tools", "Run one local specialist or the native tool gateway"),
    ]:
        p = sub.add_parser(name, help=description, description=description)
        p.add_argument("--model", choices=MODELS, required=True)
        p.add_argument(
            "--assets",
            type=Path,
            default=Path("assets"),
            help="Asset root containing model subdirectories",
        )
        p.add_argument(
            "--output",
            type=Path,
            default=Path("runs"),
            help="Experiment root. Each model gets a separate directory",
        )
        p.add_argument(
            "--dry-run",
            action="store_true",
            help="Print resolved plan without importing GPU libraries or writing files",
        )
        if name == "sft":
            p.add_argument("--stage", choices=(*STAGES, "all"), default="all")
            p.add_argument("--gpus", type=int, choices=(4, 8), default=8)
        if name == "rl":
            p.add_argument("--adapter", type=Path, help="Initial rank-192 depth adapter")
            p.add_argument(
                "--manifest", type=Path, help="Training-order JSON or JSONL with 330 mixed tasks"
            )
            p.add_argument("--image-root", type=Path)
            p.add_argument("--tool-url", help="Local native tool endpoint")
        if name == "tools":
            p.add_argument("--service", choices=("gateway", *STAGES), required=True)
            p.add_argument("--image-root", type=Path, help="Directory containing RL images")
    return cli


def load(p):
    return Path(p).read_text(encoding="utf-8")


def read_json(p):
    return json.loads(load(p))


def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(p)


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(p):
    if not p.is_file():
        raise FileNotFoundError(f"Missing input: {p}")
    return p


def identifier(value):
    if not isinstance(value, (str, int)) or not re.fullmatch(
        r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", str(value)
    ):
        raise ValueError(f"Unsafe or empty identifier: {value!r}")
    return str(value)


def local_url(url):
    u = urlsplit(url)
    if (
        u.scheme != "http"
        or u.hostname not in ("127.0.0.1", "localhost", "::1")
        or u.username is not None
        or u.password is not None
        or u.query
        or u.fragment
    ):
        raise ValueError("Use a local HTTP endpoint without credentials")
    return url.rstrip("/")


def resolve(a):
    a.backend = ROOT / "models" / a.model
    a.inputs = a.assets.resolve() / a.model
    a.run = a.output.resolve() / a.model
    a.weights = a.inputs / "model"
    if getattr(a, "manifest", None):
        a.manifest = a.manifest.resolve()
    if a.action == "tools":
        a.prompt_stage = "depth"
        a.work = a.run / "tools" / a.service
    else:
        a.work = a.run / a.action
    if a.action == "rl":
        a.manifest = a.manifest or a.inputs / "rl/manifest.json"
        a.adapter = (a.adapter or a.run / "sft/depth/train/final").resolve()
        a.tool_url = local_url(a.tool_url or DEFAULT_TOOLS[a.model])
        if not a.tool_url.endswith(urlsplit(DEFAULT_TOOLS[a.model]).path):
            raise ValueError("Tool URL does not match the native protocol")
    if a.action in ("rl", "tools"):
        a.image_root = (a.image_root or a.inputs / "rl/images").resolve()
    return a


def launch_command(a, stage=None):
    ranks = a.gpus if stage else 8
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={ranks}",
        "--module",
        f"cotex.models.{a.model}.{a.action}.train",
    ]
    if not stage:
        return cmd
    if a.model == "metis":
        return cmd + ["--stage", stage]
    target = a.work / stage
    return cmd + [
        "--stage",
        stage,
        "--assets",
        str(target),
        "--output",
        str(target / "train"),
        "--lora-rank",
        "64",
        "--save-every",
        "20",
    ]


def plan(a):
    result = {"action": a.action, "model": a.model, "output": str(a.work)}
    for k in (
        "stage",
        "manifest",
        "adapter",
        "image_root",
        "tool_url",
        "service",
    ):
        if hasattr(a, k):
            result[k] = str(getattr(a, k))
    if a.action in ("sft", "rl"):
        result["base_model"] = str(a.weights)
        result["commands"] = [
            launch_command(a, s) for s in (selected(a) if a.action == "sft" else [None])
        ]
    return result


def selected(a):
    return STAGES if a.stage == "all" else (a.stage,)


def guard(p, expected):
    if p.exists() and read_json(p) != expected:
        raise ValueError(f"Run identity changed. Use a fresh --output instead of reusing {p}")
    if not p.exists():
        write(p, expected)


def adapter(p, rank):
    cfg = read_json(require(p / "adapter_config.json"))
    if cfg["r"] != rank or cfg["lora_alpha"] != rank * 2:
        raise ValueError(f"Unexpected adapter rank or scaling in {p}")
    return digest(require(p / "adapter_model.safetensors"))


def train(a):
    from .prepare import prepare_sft, prepare_rl

    require(a.weights / "config.json")
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(ROOT.parent), os.environ.get("PYTHONPATH", "")]).rstrip(
            os.pathsep
        ),
    )
    for stage in selected(a) if a.action == "sft" else (None,):
        if stage:
            prepare_sft(a, stage)
            destination = a.work / stage / "train"
            rank = 64 * (STAGES.index(stage) + 1)
        else:
            prepare_rl(a)
            destination = a.work / "training"
            rank = 192
        if not (destination / "completed.json").is_file():
            subprocess.run(launch_command(a, stage), check=True, cwd=a.work, env=env)
        receipt = read_json(require(destination / "completed.json"))
        if receipt.get("complete") is not True and receipt.get("status") != "complete":
            raise ValueError(f"Invalid completion record in {destination}")
        if stage:
            spec = read_json(a.backend / "sft/profile.json")["stages"][stage]
            expected = spec.get("total_steps", spec.get("steps"))
            if receipt.get("task", receipt.get("stage", stage)) != stage:
                raise ValueError(f"Wrong stage in {destination}")
        else:
            spec = read_json(a.backend / "rl/profile.json")
            expected = spec["steps"]
            if receipt.get("rollouts") != spec["questions"] * spec["rollouts_per_question"]:
                raise ValueError(f"Incomplete rollouts in {destination}")
        if receipt.get("steps", expected) != expected:
            raise ValueError(f"Incomplete training in {destination}")
        adapter(destination / "final", rank)
        print(f"Verified {destination/'final'}", flush=True)


def main(argv=None):
    cli = parser()
    try:
        a = resolve(cli.parse_args(argv))
        if a.dry_run:
            print(json.dumps(plan(a), indent=2))
            return 0
        if not __debug__:
            raise ValueError("Run with Python assertions enabled")
        if sys.platform != "linux":
            raise ValueError("Use Linux for execution. --dry-run is portable.")
        import fcntl

        a.work.mkdir(parents=True, exist_ok=True)
        with (a.work / ".run.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError(f"Output already in use: {a.work}")
            if a.action in ("sft", "rl"):
                train(a)
            else:
                from .services import start

                start(a)
        return 0
    except (ValueError, KeyError, OSError, ImportError, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))
