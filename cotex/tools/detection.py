from pathlib import Path
import base64, io, json, os, threading, time
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from torchvision.ops import nms
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

ROOT = Path(os.environ["COTEX_TOOL_ROOT"])
MODEL = os.environ["COTEX_DETECTOR"]
processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
model = (
    AutoModelForZeroShotObjectDetection.from_pretrained(
        MODEL, local_files_only=True, disable_custom_kernels=True
    )
    .to("cuda")
    .eval()
)
lock = threading.Lock()
app = FastAPI()


class Request(BaseModel):
    image: str
    class_name: str


@app.get("/health")
def health():
    return {
        "ok": True,
        "backend": "grounding_dino",
        "model": "grounding-dino-base",
        "device": str(model.device),
    }


@app.post("/v1/detect")
def detect(req: Request):
    try:
        category = " ".join(req.class_name.lower().strip().rstrip(".").split())
        if not category or any(x in category for x in ["\n", "\r", ";", ".", "[", "]", "<", ">"]):
            raise ValueError("Supply a single object class, not a referring expression")
        im = Image.open(io.BytesIO(base64.b64decode(req.image, validate=True))).convert("RGB")
        w, h = im.size
        with lock, torch.inference_mode():
            inputs = processor(images=im, text=category + ".", return_tensors="pt").to("cuda")
            outputs = model(**inputs)
            r = processor.post_process_grounded_object_detection(
                outputs,
                input_ids=inputs.input_ids,
                threshold=0.35,
                text_threshold=0.25,
                target_sizes=[(h, w)],
            )[0]
        boxes = r["boxes"].detach().cpu()
        scores = r["scores"].detach().cpu()
        labels = r.get("text_labels", r.get("labels"))
        boxes[:, 0::2].clamp_(0, w)
        boxes[:, 1::2].clamp_(0, h)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        indices = torch.arange(len(boxes))[valid]
        keep = indices[nms(boxes[valid], scores[valid], 0.8)].tolist()
        detections = []
        for n, i in enumerate(keep, 1):
            detections.append(
                {
                    "id": n,
                    "bbox": [round(float(v), 3) for v in boxes[i]],
                    "score": round(float(scores[i]), 6),
                    "class_name": category,
                    "label": str(labels[i]),
                }
            )
        result = {
            "class_name": category,
            "image_size": [w, h],
            "coordinate_format": "xyxy_pixels",
            "detections": detections,
            "backend": "grounding_dino",
            "model": "grounding-dino-base",
            "revision": "12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
            "box_threshold": 0.35,
            "text_threshold": 0.25,
            "nms_iou_threshold": 0.8,
        }
        audit = {
            "time": time.time(),
            "image_rgb_sha256": __import__("hashlib")
            .sha256(str(im.size).encode() + im.tobytes())
            .hexdigest(),
            "result": result,
            "pre_nms_boxes": boxes.tolist(),
            "pre_nms_scores": scores.tolist(),
            "pre_nms_labels": [str(x) for x in labels],
            "kept_original_indices": keep,
        }
        with (ROOT / "audit/backend_requests.jsonl").open("a") as f:
            f.write(json.dumps(audit) + "\n")
        return result
    except Exception as e:
        error = {
            "time": time.time(),
            "class_name": req.class_name,
            "error": repr(e),
            "traceback": __import__("traceback").format_exc(),
        }
        with (ROOT / "audit/backend_errors.jsonl").open("a") as fh:
            fh.write(json.dumps(error) + "\n")
        print(json.dumps(error), flush=True)
        raise HTTPException(status_code=500, detail=repr(e)) from e


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ["COTEX_TOOL_PORT"]), log_level="warning")
