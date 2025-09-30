
import os, json, sys
import numpy as np
import cv2
import tensorflow as tf
from mcp.server.fastmcp import FastMCP


MODEL_PATH = "C:\\Users\\kikol\\Desktop\\CODIGO_TESE\\trained_model_optimized.keras"
CONFIG_PATH = "C:\\Users\\kikol\\Desktop\\CODIGO_TESE\\inference_config.json"

MODEL = tf.keras.models.load_model(MODEL_PATH)


BEST = {}
if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        BEST = json.load(f)

DEFAULT_THRESHOLD = float(BEST.get("threshold", 0.630))
RESIZE_W = int(BEST.get("resize_width", 440))
RESIZE_H = int(BEST.get("resize_height", 150))
TARGET_SIZE = (RESIZE_W, RESIZE_H)  


def img_preprocess_single(img_bgr: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    y_eq = clahe.apply(y)
    eq = cv2.merge((y_eq, cr, cb))
    bgr = cv2.cvtColor(eq, cv2.COLOR_YCrCb2BGR)
    return bgr / 255.0

mcp = FastMCP("diagnosis-agent")

@mcp.tool()
def predict_image(path: str, threshold: float = None) -> dict:

    thr = DEFAULT_THRESHOLD if (threshold is None) else float(threshold)
    if not os.path.exists(path):
        return {"error": f"File not found: {path}"}
    img = cv2.imread(path)
    if img is None:
        return {"error": f"Could not read image: {path}"}
    img = cv2.resize(img, TARGET_SIZE)
    x = img_preprocess_single(img)
    x = np.expand_dims(x, 0)
    prob = float(MODEL.predict(x, verbose=0)[0][0])
    label = 1 if prob > thr else 0
    return {"label": label, "prob": prob, "path": path, "threshold": thr}

@mcp.tool()
def predict_folder(folder: str, threshold: float = None) -> list[dict]:
    """
    Diagnose all images in a folder (.png/.jpg/.jpeg).
    Returns a list of {"file","label","prob"} (or {"file","error"}).
    """
    thr = DEFAULT_THRESHOLD if (threshold is None) else float(threshold)
    if not os.path.isdir(folder):
        return [{"error": f"Folder not found: {folder}"}]
    out = []
    valid = (".png", ".jpg", ".jpeg")
    for fname in sorted(os.listdir(folder)):
        if not fname.lower().endswith(valid):
            continue
        path = os.path.join(folder, fname)
        try:
            img = cv2.imread(path)
            if img is None:
                out.append({"file": fname, "error": "cannot read"})
                continue
            img = cv2.resize(img, TARGET_SIZE)
            x = img_preprocess_single(img)
            x = np.expand_dims(x, 0)
            prob = float(MODEL.predict(x, verbose=0)[0][0])
            label = 1 if prob > thr else 0
            out.append({"file": fname, "label": label, "prob": prob})
        except Exception as e:
            out.append({"file": fname, "error": str(e)})
    return out


if __name__ == "__main__":

        mcp.run(transport="stdio")
