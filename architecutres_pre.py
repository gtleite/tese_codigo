import os, cv2, random, json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from typing import Tuple, Callable
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    f1_score, confusion_matrix, precision_score, recall_score, accuracy_score
)
from sklearn.utils import class_weight as sk_class_weight

import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping  


SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

POS_DIR = "C:\\Users\\kikol\\Desktop\\tese\\Positive_Cases"
NEG_DIR = "C:\\Users\\kikol\\Desktop\\tese\\Negative_Cases"
SAVE_DIR = "C:\\Users\\kikol\\Desktop\\CODIGO_TESE\\nopt"
os.makedirs(SAVE_DIR, exist_ok=True)

EPOCHS_MAX  = 50        
BATCH_SIZE  = 32
LR          = 1e-3
THRESHOLD   = 0.50      
ES_PATIENCE = 5         


from tensorflow.keras.applications import (
    EfficientNetB0, DenseNet121, ResNet50, MobileNetV3Large
)
from tensorflow.keras.applications.efficientnet import preprocess_input as effnet_pre
from tensorflow.keras.applications.densenet   import preprocess_input as densenet_pre
from tensorflow.keras.applications.resnet     import preprocess_input as resnet_pre
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input as mobv3_pre

MODEL_SPECS = [
    ("EfficientNetB0", EfficientNetB0,     effnet_pre,  (224, 224)),
    ("DenseNet121",    DenseNet121,        densenet_pre,(224, 224)),
    ("ResNet50",       ResNet50,           resnet_pre,  (224, 224)),
    ("MobileNetV3L",   MobileNetV3Large,   mobv3_pre,   (224, 224)),
]


def clahe_rgb(img_bgr: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(y)
    eq_bgr = cv2.cvtColor(cv2.merge((y_eq, cr, cb)), cv2.COLOR_YCrCb2BGR)
    rgb = cv2.cvtColor(eq_bgr, cv2.COLOR_BGR2RGB)
    return (rgb.astype(np.float32) / 255.0)

def load_dataset(pos_dir: str, neg_dir: str, resize_hw=(440,150)):
    X, y = [], []
    for path, label in [(pos_dir, 1), (neg_dir, 0)]:
        for fname in os.listdir(path):
            img = cv2.imread(os.path.join(path, fname))
            if img is None: continue
            img = cv2.resize(img, resize_hw, interpolation=cv2.INTER_AREA)
            X.append(clahe_rgb(img)); y.append(label)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)

def resize_and_preprocess(x: np.ndarray, target_hw: Tuple[int,int], pre_fn: Callable) -> np.ndarray:
    H, W = target_hw
    x255 = (x * 255.0).astype(np.float32)
    resized = np.stack([cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA) for img in x255], axis=0)
    return pre_fn(resized)

def build_frozen_model(backbone_ctor, input_shape, dropout=0.3, weights="imagenet"):
    base = backbone_ctor(include_top=False, weights=weights, input_shape=input_shape)
    base.trainable = False  # freeze
    inp = layers.Input(shape=input_shape)
    x = base(inp, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return Model(inp, out)

def save_confusion(cm, out_path, title="Confusion Matrix (Test)"):
    plt.figure(figsize=(4, 3.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Neg (0)", "Pos (1)"], yticklabels=["Neg (0)", "Pos (1)"])
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(title)
    plt.tight_layout(); plt.savefig(out_path, dpi=220, bbox_inches="tight"); plt.close()

def save_roc(y_true, probs, out_path, label=None):
    fpr, tpr, _ = roc_curve(y_true, probs)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(4.2, 3.6))
    plt.plot(fpr, tpr, label=f"{label or 'Model'} (AUC={roc_auc:.3f})")
    plt.plot([0,1], [0,1], "k--"); plt.xlim(0,1); plt.ylim(0,1)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (Test)"); plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(out_path, dpi=220, bbox_inches="tight"); plt.close()
    return fpr, tpr, roc_auc

def save_pr(y_true, probs, out_path, label=None):
    prec, rec, _ = precision_recall_curve(y_true, probs)
    ap = average_precision_score(y_true, probs)
    plt.figure(figsize=(4.2, 3.6))
    plt.plot(rec, prec, label=f"{label or 'Model'} (AP={ap:.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.xlim(0,1); plt.ylim(0,1)
    plt.title("Precision–Recall Curve (Test)"); plt.legend(loc="lower left")
    plt.tight_layout(); plt.savefig(out_path, dpi=220, bbox_inches="tight"); plt.close()
    return ap

def save_learning_curves(history, out_dir, name):
    # Accuracy
    plt.figure(figsize=(5,3.2))
    plt.plot(history.history["accuracy"], label="Train Acc")
    plt.plot(history.history["val_accuracy"], label="Val Acc")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title(f"Learning Curve — Accuracy ({name})")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "learning_curve_accuracy.png"), dpi=220, bbox_inches="tight"); plt.close()
    # Loss
    plt.figure(figsize=(5,3.2))
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title(f"Learning Curve — Loss ({name})")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "learning_curve_loss.png"), dpi=220, bbox_inches="tight"); plt.close()


print("[INFO] Loading dataset...")
images, labels = load_dataset(POS_DIR, NEG_DIR, resize_hw=(440,150))
if len(images) == 0:
    raise RuntimeError("No images found. Check POS_DIR/NEG_DIR.")

X_tr, X_tmp, y_tr, y_tmp = train_test_split(images, labels, test_size=0.40, stratify=labels, random_state=SEED)
X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
print(f"[INFO] Train={X_tr.shape[0]} | Val={X_va.shape[0]} | Test={X_te.shape[0]}")


classes = np.unique(y_tr)
cw = sk_class_weight.compute_class_weight(class_weight="balanced", classes=classes, y=y_tr)
class_weights = {int(c): float(w) for c, w in zip(classes, cw)}
print("[INFO] Class weights:", class_weights)


roc_overlay, summary = [], []

for name, ctor, pre_fn, (H, W) in MODEL_SPECS:
    print(f"\n===== {name} (frozen, ES patience={ES_PATIENCE}, t=0.50) =====")
    out_dir = os.path.join(SAVE_DIR, name); os.makedirs(out_dir, exist_ok=True)

    # Per-backbone preprocessing
    Xtr = resize_and_preprocess(X_tr, (H, W), pre_fn)
    Xva = resize_and_preprocess(X_va, (H, W), pre_fn)
    Xte = resize_and_preprocess(X_te, (H, W), pre_fn)

    # Build & train (head-only, early stopping)
    model = build_frozen_model(ctor, (H, W, 3), dropout=0.3, weights="imagenet")
    model.compile(optimizer=Adam(LR), loss="binary_crossentropy", metrics=["accuracy"])
    es = EarlyStopping(monitor="val_loss", patience=ES_PATIENCE, restore_best_weights=True)
    history = model.fit(
        Xtr, y_tr,
        validation_data=(Xva, y_va),
        epochs=EPOCHS_MAX, batch_size=BATCH_SIZE,
        callbacks=[es],
        verbose=1, class_weight=class_weights
    )

    # Save learning curves
    save_learning_curves(history, out_dir, name)

    # Test evaluation at fixed t=0.5
    test_prob = model.predict(Xte, verbose=0).flatten()
    test_pred = (test_prob > THRESHOLD).astype(int)

    cm = confusion_matrix(y_te, test_pred)
    save_confusion(cm, os.path.join(out_dir, "confusion_matrix.png"),
                   title=f"Confusion Matrix (Test) — {name}")

    fpr, tpr, rocA = save_roc(y_te, test_prob, os.path.join(out_dir, "roc.png"), label=name)
    ap = save_pr(y_te, test_prob, os.path.join(out_dir, "pr.png"), label=name)

    acc = accuracy_score(y_te, test_pred)
    prec = precision_score(y_te, test_pred, zero_division=0)
    rec = recall_score(y_te, test_pred, zero_division=0)
    f1 = f1_score(y_te, test_pred, zero_division=0)

    summary.append({
        "model": name, "AUC": float(rocA), "AP": float(ap),
        "threshold": THRESHOLD, "accuracy": float(acc),
        "precision": float(prec), "recall": float(rec), "F1": float(f1),
        "cm": cm.tolist(),
        "epochs_ran": len(history.history["loss"])
    })
    roc_overlay.append((name, fpr, tpr, rocA))
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(summary[-1], f, indent=2)


plt.figure(figsize=(5,4))
for name, fpr, tpr, rocA in roc_overlay:
    plt.plot(fpr, tpr, label=f"{name} (AUC={rocA:.3f})")
plt.plot([0,1], [0,1], "k--")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve (Test) — All Pretrained (Frozen) Models")
plt.legend(loc="lower right"); plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, "roc_overlay.png"), dpi=220, bbox_inches="tight"); plt.close()

with open(os.path.join(SAVE_DIR, "summary_all_models.json"), "w") as f:
    json.dump(summary, f, indent=2)

print(f"\n[DONE] Figures + metrics saved under: {SAVE_DIR}")
