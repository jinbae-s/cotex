from pathlib import Path
import json, hashlib, torch

ROOT = Path.cwd()
SPEC = json.loads((ROOT / "protocol.json").read_text())
PROOF = Path(SPEC.get("analysis_proof", Path(SPEC["analysis_root"]) / "analysis_verified.json"))


def allowed_basis(name):
    f = Path(SPEC["analysis_root"]) / "basis" / (hashlib.sha256(name.encode()).hexdigest() + ".pt")
    rec = torch.load(f, map_location="cpu", mmap=True, weights_only=False)
    assert rec["module"] == name and rec["report"]["protected_rank"] == 64
    return rec["allowed"]
