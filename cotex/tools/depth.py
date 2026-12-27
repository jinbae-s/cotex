import os, sys, json, time, hashlib, threading, base64
from pathlib import Path
import cv2, numpy as np, torch
import torch.nn.functional as F
from torchvision.transforms import Compose
from fastapi import FastAPI, HTTPException
import uvicorn

R = Path(os.environ["COTEX_TOOLS"])
D = Path(os.environ["COTEX_TOOL_ROOT"]) / "depth_cache"
(D / "tool_cache").mkdir(parents=True, exist_ok=True)
W = R / "depth_weights"
sys.path.insert(0, str(R / "upstream_v1"))
os.chdir(R / "upstream_v1")
from depth_anything.dpt import DepthAnything
from depth_anything.util.transform import Resize, NormalizeImage, PrepareForNet

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model = DepthAnything(json.loads((W / "config.json").read_text()))
model.load_state_dict(
    torch.load(W / "pytorch_model.bin", map_location="cpu", weights_only=True), strict=True
)
model = model.eval().cuda()
transform = Compose(
    [
        Resize(
            width=518,
            height=518,
            resize_target=False,
            keep_aspect_ratio=True,
            ensure_multiple_of=14,
            resize_method="lower_bound",
            image_interpolation_method=cv2.INTER_CUBIC,
        ),
        NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        PrepareForNet(),
    ]
)
lock = threading.Lock()
app = FastAPI()


@app.get("/health")
def health():
    return {
        "ready": True,
        "model": "DepthAnything_V1_Large",
        "device": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "dtype": "float32",
    }


@app.post("/depth_at_points")
def query(payload: dict):
    event = {
        "time": time.time(),
        "context": payload.get("context"),
        "points": payload.get("points"),
        "success": False,
    }
    with lock:
        try:
            raw = np.frombuffer(base64.b64decode(payload["image_png_base64"]), np.uint8)
            image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Cannot decode PIL image")
            (h, w) = image.shape[:2]
            points = payload["points"]
            event["image_size"] = [w, h]
            if not isinstance(points, dict) or not 1 <= len(points) <= 32:
                raise ValueError("points must map 1..32 names to (x,y) pixel coordinates")
            checked = {}
            for label, xy in points.items():
                if not isinstance(label, str) or not isinstance(xy, (list, tuple)) or len(xy) != 2:
                    raise ValueError('Use points={"A":(x_a,y_a),"B":(x_b,y_b)}')
                (x, y) = map(float, xy)
                if not (np.isfinite(x) and np.isfinite(y) and (0 <= x < w) and (0 <= y < h)):
                    raise ValueError(
                        f"Point {label} outside current image {w}x{h}; use its current pixel coordinates"
                    )
                checked[label] = (min(w - 1, int(round(x))), min(h - 1, int(round(y))))
            key = hashlib.sha256(image.tobytes() + str(image.shape).encode()).hexdigest()
            cache = D / "tool_cache" / f"{key}.npy"
            start = time.monotonic()
            if cache.exists():
                depth = np.load(cache, allow_pickle=False)
                hit = True
            else:
                x = transform({"image": cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0})["image"]
                with torch.inference_mode():
                    pred = model(torch.from_numpy(x).unsqueeze(0).cuda())
                    depth = (
                        F.interpolate(pred[None], (h, w), mode="bilinear", align_corners=False)[
                            0, 0
                        ]
                        .cpu()
                        .numpy()
                    )
                assert depth.shape == (h, w) and np.isfinite(depth).all()
                np.save(cache, depth.astype("float32"), allow_pickle=False)
                hit = False
            values = {label: float(depth[y, x]) for (label, (x, y)) in checked.items()}
            ranked = sorted(values, key=values.get, reverse=True)
            result = {
                "image_size": [w, h],
                "coordinate_system": "pixel (x,y) of the supplied PIL image",
                "inverse_depth": values,
                "near_to_far": ranked,
                "closer_point": (
                    ranked[0] if len(values) > 1 and values[ranked[0]] > values[ranked[1]] else None
                ),
                "larger_is_closer": True,
                "units": "relative inverse depth, not meters",
            }
            event.update(
                success=True,
                sampled_pixels=checked,
                inverse_depth=values,
                image_pixel_sha256=key,
                cache_hit=hit,
                seconds=time.monotonic() - start,
            )
            return result
        except Exception as exc:
            event["error"] = repr(exc)
            raise HTTPException(status_code=422, detail=str(exc))
        finally:
            with (Path(os.environ["COTEX_TOOL_ROOT"]) / "audit/depth_calls.jsonl").open("a") as f:
                f.write(json.dumps(event) + "\n")
                f.flush()
                os.fsync(f.fileno())


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=32059, workers=1)
