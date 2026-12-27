"""Build native run descriptors without mutating input assets or model code."""

from collections import Counter
import hashlib
import json
import shutil
import warnings

from .cli import STAGES, adapter, digest, guard, identifier, load, read_json, require


def prepare_sft(a, stage):
    profile = read_json(a.backend / "sft/profile.json")
    basis = a.inputs / "calibration"
    stage_dir = a.work / stage
    idx = STAGES.index(stage)
    prefix = a.work / STAGES[idx - 1] / "train/final" if idx else None
    data = a.inputs / "sft" / stage / "train.parquet"
    identity = {
        "model": a.model,
        "world_size": a.gpus,
        "weights": str(a.weights),
        "base_config": digest(a.weights / "config.json"),
        "dataset": digest(require(data)),
        "prompt": digest(a.backend / "prompts" / f"{stage}.txt"),
        "prefix": adapter(prefix, idx * 64) if idx else None,
        "basis": str(basis),
    }
    paths = data.with_name("train_paths.json")
    if paths.exists():
        identity["image_map"] = digest(paths)
    if a.model == "metis":
        # The original calibration run separates the audit from the tensor archive.
        if (basis / "archive/basis").is_dir() and not (basis / "basis").is_dir():
            basis = basis / "archive"
        proof = basis / "analysis_verified.json"
        if not proof.exists() and basis.resolve().name == "archive":
            proof = basis.resolve().parent / "audit/analysis_verified.json"
            profile["analysis_proof"] = str(proof)
        identity["analysis"] = digest(require(proof))
        if not (basis / "basis").is_dir():
            raise FileNotFoundError(basis / "basis")
        profile.update(model=str(a.weights), analysis_root=str(basis))
        for i, name in enumerate(STAGES):
            profile["stages"][name].update(
                dataset=str(a.inputs / "sft" / name / "train.parquet"),
                prefix=str(a.work / STAGES[i - 1] / "train/final") if i else None,
            )
        guard(stage_dir / "inputs.json", identity)
        guard(a.work / "protocol.json", profile)
    else:
        spec = profile["stages"][stage]
        if (
            identity["dataset"] != spec["dataset_sha256"]
            or identity["prompt"] != spec["system_SHA256"]
        ):
            raise ValueError(
                f"{stage} does not match the original DeepEyesV2 data or prompt fingerprint"
            )
        for path in (
            "basis/summary.json",
            "basis/completed.json",
            "basis/allowed.safetensors",
            "full_delta/manifest.json",
        ):
            require(basis / path)
        identity["analysis"] = digest(basis / "basis/summary.json")
        protection = basis / stage / "protection" if idx else None
        if protection:
            identity["protection"] = digest(require(protection / "completed.json"))
            require(protection / "ocr_forbidden.safetensors")
            receipt = read_json(protection / "completed.json")
            key = "ocr_checkpoint_sha256" if stage == "detection" else "frozen_prefix_sha256"
            if receipt.get(key) != identity["prefix"]:
                warnings.warn(
                    f"{stage} protection does not verify the current prefix adapter. "
                    "Check its calibration provenance before claiming an exact reproduction.",
                    stacklevel=2,
                )
        spec.update(
            model=str(a.weights),
            dataset=str(data),
            image_root=str(data.parent),
            subspace_root=str(basis / "basis"),
            frozen_prefix_adapter=str(prefix) if idx else None,
            ocr_protection_root=str(protection) if idx else None,
        )
        guard(stage_dir / "inputs.json", identity)
        guard(stage_dir / "run_spec.json", spec)


def image(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Image outside --image-root: {name}")
    return require(path)


def read_rows(manifest):
    raw = load(require(manifest))
    rows = (
        json.loads(raw)
        if manifest.suffix == ".json"
        else [json.loads(x) for x in raw.splitlines() if x.strip()]
    )
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty manifest")
    ids = set()
    for row in rows:
        row["id"] = identifier(row["id"])
        if row["id"] in ids:
            raise ValueError(f"Duplicate id {row['id']}")
        ids.add(row["id"])
        if not isinstance(row["question"], str) or not row["question"].strip():
            raise ValueError(f"Missing question in {row['id']}")
    return rows


def prepare_rl(a):
    profile = read_json(a.backend / "rl/profile.json")
    manifest = read_rows(a.manifest)
    if Counter(row["tool"] for row in manifest) != profile["rows"]:
        raise ValueError("Expected the training-order 166 OCR, 87 detection and 77 depth examples")
    profile.update(
        model=str(a.weights),
        initial_adapter=str(a.adapter),
        initial_adapter_SHA256=adapter(a.adapter, 192),
        manifest_sha256=digest(a.manifest),
        tool_server_url=a.tool_url,
    )
    prompts = {t: load(a.backend / "prompts" / f"{t}.txt") for t in STAGES}
    data = []
    for row in manifest:
        path = image(a.image_root, row["image"])
        sha = digest(path)
        if row.get("sha256", row.get("image_sha256", sha)) != sha:
            raise ValueError(f"Image digest mismatch for {row['id']}")
        item = {k: row[k] for k in ("id", "tool", "question", "ground_truth")}
        item["image"] = str(path)
        if a.model == "metis":
            task = row["tool"]
            item.update(system=prompts[task], system_images=[], ICL=0, image_sha256=sha)
            if (
                hashlib.sha256(item["system"].encode()).hexdigest()
                != profile["system_SHA256"][task]
            ):
                raise ValueError(f"Metis {task} prompt mismatch")
        else:
            item["sha256"] = sha
        data.append(item)
    if a.model == "deepeyesv2":
        system = a.backend / "prompts/depth.txt"
        if digest(system) != profile["system_SHA256"]:
            raise ValueError("DeepEyesV2 prompt mismatch")

    guard(a.work / "protocol.json", profile)
    guard(a.work / "data/manifest.json", data)
    if a.model == "deepeyesv2":
        shutil.copyfile(system, a.work / "system.txt")
    for name in ("audit", "training", "rollouts", "http_images"):
        (a.work / name).mkdir(exist_ok=True)
