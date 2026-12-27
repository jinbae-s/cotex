from __future__ import annotations

import argparse
import base64
import os
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from PIL import Image
from pydantic import BaseModel


class OCRRequest(BaseModel):
    image: str


def decode_image(value: str) -> Image.Image:
    encoded = value.split(",", 1)[1] if "," in value else value
    return Image.open(BytesIO(base64.b64decode(encoded))).convert("RGB")


class SVTRRecognizer:
    def __init__(self, repo: Path, config: Path, checkpoint: Path, device_id: int) -> None:
        self.repo = repo
        self.config_path = config
        self.checkpoint = checkpoint
        self.device_id = device_id
        self.model: Any = None

    def load(self) -> None:
        os.chdir(self.repo)
        sys.path.insert(0, str(self.repo))
        from tools.engine.config import Config
        from tools.infer_rec import OpenRecognizer

        cfg = Config(str(self.config_path)).cfg
        cfg["Global"]["pretrained_model"] = str(self.checkpoint)
        cfg["Global"]["distributed"] = False
        cfg["Global"]["device"] = "gpu"
        self.model = OpenRecognizer(
            config=cfg, backend="torch", use_gpu="true", numId=self.device_id
        )

    def recognize(self, image: Image.Image) -> dict[str, Any]:
        if self.model is None:
            raise RuntimeError("OCR model is not loaded")
        start = time.perf_counter()
        # OpenRecognizer's path input applies its DecodeImagePIL operator; its
        # numpy shortcut intentionally skips that operator and is incompatible
        # with this checkpoint's preprocessing pipeline.
        with tempfile.NamedTemporaryFile(suffix=".png", dir="/dev/shm") as handle:
            image.save(handle.name, format="PNG")
            result = self.model(img_path=handle.name, batch_num=1)[0]
        return {
            "text": result["text"],
            "score": float(result["score"]),
            "latency_ms": (time.perf_counter() - start) * 1000.0,
            "backend": "svtrv2",
            "model": "SVTRv2-B",
        }


def create_app(recognizer: SVTRRecognizer) -> FastAPI:
    state: dict[str, Any] = {"loaded": False, "error": None}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            await run_in_threadpool(recognizer.load)
            state["loaded"] = True
        except Exception as exc:
            state["error"] = f"{type(exc).__name__}: {exc}"
            raise
        yield

    app = FastAPI(title="OCR Backend", version="1.0", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "ok": state["loaded"] and state["error"] is None,
            "loaded": state["loaded"],
            "error": state["error"],
            "capabilities": {
                "backend": "svtrv2",
                "model": "SVTRv2-B",
                "task": "cropped scene-text recognition",
            },
        }

    @app.post("/v1/recognize")
    async def recognize(request: OCRRequest) -> dict[str, Any]:
        if not state["loaded"]:
            raise HTTPException(status_code=503, detail=state["error"] or "not loaded")
        try:
            image = decode_image(request.image)
            return await run_in_threadpool(recognizer.recognize, image)
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail=f"OCR failed: {type(exc).__name__}: {exc}"
            ) from exc

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30700)
    args = parser.parse_args()
    for path in (args.repo, args.config, args.checkpoint):
        if not path.exists():
            raise FileNotFoundError(path)

    import uvicorn

    uvicorn.run(
        create_app(SVTRRecognizer(args.repo, args.config, args.checkpoint, args.device_id)),
        host=args.host,
        port=args.port,
        workers=1,
    )


if __name__ == "__main__":
    main()
