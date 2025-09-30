
import os
import sys
import json
import csv
import cv2
import numpy as np
import tensorflow as tf
from typing import Tuple, List, Optional


import tkinter as tk
from tkinter import filedialog, messagebox




MODEL_PATH = "C:\\Users\\kikol\\Desktop\\CODIGO_TESE\\trained_model_optimized.keras"
CONFIG_PATH = "C:\\Users\\kikol\\Desktop\\CODIGO_TESE\\inference_config.json"




model = tf.keras.models.load_model(MODEL_PATH)

threshold = 0.630
resize_w, resize_h = 440, 150
if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, "r") as f:
        cfg = json.load(f)
        threshold = float(cfg.get("threshold", 0.630))
        resize_w = int(cfg.get("resize_width", 440))
        resize_h = int(cfg.get("resize_height", 150))




def img_preprocess_single(img_bgr: np.ndarray) -> np.ndarray:
    """CLAHE YCrCb preprocessing used during training."""
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    y_eq = clahe.apply(y)
    eq = cv2.merge((y_eq, cr, cb))
    bgr = cv2.cvtColor(eq, cv2.COLOR_YCrCb2BGR)
    return bgr / 255.0


def predict_image(path: str) -> Tuple[int, float]:
    """Predict a single image. Returns (label, prob)."""
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    img = cv2.resize(img, (resize_w, resize_h))
    x = img_preprocess_single(img)
    x = np.expand_dims(x, axis=0)
    prob = float(model.predict(x, verbose=0)[0][0])
    label = 1 if prob > threshold else 0
    print(f"{os.path.basename(path)} -> label={label}, prob={prob:.4f}, thr={threshold:.2f}")
    return label, prob

def predict_folder(folder: str, out_csv: Optional[str] = None) -> List[dict]:
    """Predict all images in a folder. Optionally save results to CSV.
    Returns a list of {file, label, prob}."""
    if not os.path.isdir(folder):
        raise ValueError(f"Folder not found: {folder}")

    rows = []
    for fname in sorted(os.listdir(folder)):
        if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        path = os.path.join(folder, fname)
        try:
            label, prob = predict_image(path)
            rows.append({"file": fname, "label": int(label), "prob": float(prob)})
        except Exception as e:
            print(f"ERROR {fname}: {e}")
            rows.append({"file": fname, "label": None, "prob": None, "error": str(e)})

    if out_csv:
        fieldnames = ["file", "label", "prob", "error"]
      
        for r in rows:
            if "error" not in r:
                r["error"] = ""
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        print(f"Saved CSV: {os.path.abspath(out_csv)} ({len(rows)} rows)")

    valid = [r for r in rows if r.get("label") is not None]
    pos = sum(1 for r in valid if r["label"] == 1)
    neg = sum(1 for r in valid if r["label"] == 0)
    print(f"Summary: positives={pos}, negatives={neg}, total_valid={len(valid)}, threshold={threshold:.2f}")
    return rows



def run_interactive():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

   
    is_folder = messagebox.askyesno(
        "Choose mode",
        "Do you want to classify a WHOLE FOLDER?\n\nYes = pick a folder\nNo = pick a single image",
        parent=root
    )

    if is_folder:
        folder = filedialog.askdirectory(title="Select a folder to batch classify", parent=root)
        if not folder:
            print("No folder selected.")
            root.destroy()
            return
        out_csv = os.path.join(folder, "predictions.csv")
        rows = predict_folder(folder, out_csv=out_csv)
        messagebox.showinfo(
            "Batch complete",
            f"Processed {len(rows)} files.\nSaved CSV:\n{out_csv}",
            parent=root
        )
    else:
        filetypes = [("Image files", "*.png *.jpg *.jpeg"), ("All files", "*.*")]
        path = filedialog.askopenfilename(
            title="Select an image to classify",
            filetypes=filetypes,
            parent=root
        )
        if not path:
            print("No file selected.")
            root.destroy()
            return
        try:
            label, prob = predict_image(path)
            label_text = "POSITIVE (1)" if label == 1 else "NEGATIVE (0)"
            messagebox.showinfo(
                "Classification result",
                f"File: {os.path.basename(path)}\n"
                f"Prediction: {label_text}\n"
                f"Probability: {prob:.4f}\n"
                f"Threshold: {threshold:.2f}",
                parent=root
            )
        except Exception as e:
            messagebox.showerror("Error", str(e), parent=root)

    root.destroy()



if __name__ == "__main__":
    if len(sys.argv) > 1:
    
        in_path = sys.argv[1]
        if os.path.isdir(in_path):
            out_csv = os.path.join(in_path, "predictions.csv")
            predict_folder(in_path, out_csv=out_csv)
        else:
            predict_image(in_path)
    else:
       
        run_interactive()
