"""Call the OCR and detection services with the active PIL image."""

import base64
from io import BytesIO
import os

import requests
from PIL import Image


def _image_value(image):
    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL image")
    output = BytesIO()
    image.convert("RGB").save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


def query_ocr(image, context=None):
    url = os.environ.get("OCR_SERVER_URL", "http://127.0.0.1:31159/v1/recognize")
    response = requests.post(url, json={"image": _image_value(image)}, timeout=300)
    response.raise_for_status()
    return response.json()


def query_detection(image, class_name, context=None):
    url = os.environ.get("GROUNDING_DINO_SERVER_URL", "http://127.0.0.1:31169/v1/detect")
    response = requests.post(
        url, json={"image": _image_value(image), "class_name": class_name}, timeout=300
    )
    response.raise_for_status()
    return response.json()


def depth_at_points(image, points, context="training"):
    r = requests.post(
        "http://127.0.0.1:32059/depth_at_points",
        json={"image_png_base64": _image_value(image), "points": points, "context": context},
        timeout=300,
    )
    if r.status_code == 422:
        raise ValueError(r.json()["detail"])
    r.raise_for_status()
    return r.json()
