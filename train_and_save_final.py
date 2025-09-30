import os
import cv2
import json
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (classification_report, roc_auc_score, confusion_matrix,
                             roc_curve, auc, f1_score)
from sklearn.utils import class_weight
import optuna


SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# prepross

def img_preprocess(images):
    processed_images = []
    for img in images:
        ycrcb_img = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb_img)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        y_eq = clahe.apply(y)
        eq_ycrcb_img = cv2.merge((y_eq, cr, cb))
        eq_image = cv2.cvtColor(eq_ycrcb_img, cv2.COLOR_YCrCb2BGR)
        image = eq_image / 255.0
        processed_images.append(image)
    return np.array(processed_images)

def img_grayscale(images):
    processed_images = []
    for img in images:
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_norm = img_gray / 255.0
        processed_images.append(img_norm)
    return np.array(processed_images)


# Dataset Loading

positive_dir = "C:/Users/kikol/Desktop/tese/Positive_Cases"
negative_dir = "C:/Users/kikol/Desktop/tese/Negative_Cases"

raw_images, raw_labels = [], []

for path, label in [(positive_dir, 1), (negative_dir, 0)]:
    for file in os.listdir(path):
        img = cv2.imread(os.path.join(path, file))
        if img is not None:
            img = cv2.resize(img, (440, 150))
            raw_images.append(img)
            raw_labels.append(label)

raw_images = np.array(raw_images)
raw_labels = np.array(raw_labels)

print(f"TOTAL images: {len(raw_images)} | Pos: {np.sum(raw_labels==1)} | Neg: {np.sum(raw_labels==0)}")


# Preprocess 

images = img_preprocess(raw_images)
img_height, img_width, num_channels = images[0].shape
print("Image shape:", images.shape, "| dtype:", images.dtype)


# Data Splitting

train_images, temp_images, train_labels, temp_labels = train_test_split(
    images, raw_labels, test_size=0.40, stratify=raw_labels, random_state=SEED
)

val_images, test_images, val_labels, test_labels = train_test_split(
    temp_images, temp_labels, test_size=0.50, stratify=temp_labels, random_state=SEED
)

print("Train:", train_images.shape, "| Pos:", np.sum(train_labels==1), "| Neg:", np.sum(train_labels==0))
print("Val  :", val_images.shape,   "| Pos:", np.sum(val_labels==1),   "| Neg:", np.sum(val_labels==0))
print("Test :", test_images.shape,  "| Pos:", np.sum(test_labels==1),  "| Neg:", np.sum(test_labels==0))


# Hyperparameter Optimization 

def create_model(trial):
    model = Sequential()
    log_num_filter = trial.suggest_int('log_num_filter_input', 2, 4)
    num_filter = 2 ** log_num_filter
    f_size = trial.suggest_categorical('f_size_input', [3, 5, 7])
    model.add(Conv2D(num_filter, (f_size, f_size), activation='relu',
                     input_shape=(img_height, img_width, num_channels)))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    n_layers = trial.suggest_int('n_conv_layers', 1, 3)
    for i in range(n_layers):
        if i == 0:
            log_num_filter = trial.suggest_int(f'num_filter_conv_{i}', 3, 6)
        elif i == 1:
            log_num_filter = trial.suggest_int(f'num_filter_conv_{i}', 5, 7)
        else:
            log_num_filter = trial.suggest_int(f'num_filter_conv_{i}', 7, 10)
        num_filter = 2 ** log_num_filter
        model.add(Conv2D(num_filter, (f_size, f_size), activation='relu'))
        model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Flatten())

    n_dense = trial.suggest_int('n_dense_layers', 1, 5)
    for j in range(n_dense):
        log_num_hidden = trial.suggest_int(f'num_hidden_dense_{j}', 5, 7)
        model.add(Dense(2 ** log_num_hidden, activation='relu'))

    dropout_rate = trial.suggest_categorical('dropout_rate_conv', [0.2, 0.5])
    model.add(Dropout(rate=dropout_rate))
    model.add(Dense(1, activation='sigmoid'))

    lr = trial.suggest_float('lr', 1e-5, 1e-1, log=True)
    model.compile(optimizer=Adam(learning_rate=lr),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model

def objective(trial):
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = []
    for tr_idx, val_idx in kf.split(train_images, train_labels):
        X_tr, X_val = train_images[tr_idx], train_images[val_idx]
        y_tr, y_val = train_labels[tr_idx], train_labels[val_idx]

        model = create_model(trial)

    
        es = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

        model.fit(X_tr, y_tr,
                  validation_data=(X_val, y_val),
                  epochs=20, batch_size=32, verbose=0,
                  callbacks=[es])
        loss, acc = model.evaluate(X_val, y_val, verbose=0)
        scores.append(acc)
    return np.mean(scores)

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=15)  

best_params = study.best_params
print("Best Optuna params:", best_params)


# Build final model from best params

def create_dynamic_model(hyperparams):
    model = Sequential()
    model.add(Conv2D(2 ** hyperparams['log_num_filter_input'],
                     (hyperparams['f_size_input'], hyperparams['f_size_input']),
                     activation='relu',
                     input_shape=(img_height, img_width, num_channels)))
    model.add(MaxPooling2D(pool_size=(2, 2)))

    for i in range(1, hyperparams['n_conv_layers']):
        key = f'num_filter_conv_{i-1}'
        if key in hyperparams:
            model.add(Conv2D(2 ** hyperparams[key],
                             (hyperparams['f_size_input'], hyperparams['f_size_input']),
                             activation='relu'))
            model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Flatten())

    for j in range(hyperparams['n_dense_layers']):
        key = f'num_hidden_dense_{j}'
        model.add(Dense(2 ** hyperparams[key], activation='relu'))

    model.add(Dropout(rate=hyperparams['dropout_rate_conv']))
    model.add(Dense(1, activation='sigmoid'))
    return model


# Final training 

class_weights = None

model = create_dynamic_model(best_params)
model.compile(optimizer=Adam(learning_rate=best_params['lr']),
              loss='binary_crossentropy',
              metrics=['accuracy'])

es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = model.fit(
    train_images, train_labels,
    validation_data=(val_images, val_labels),  
    epochs=40, batch_size=32,
    verbose=1, class_weight=class_weights,
    callbacks=[es]
)




val_prob = model.predict(val_images, verbose=0).flatten()
best_thresh, best_f1 = 0.5, 0.0
for t in np.arange(0.1, 0.9, 0.01):
    f1 = f1_score(val_labels, (val_prob > t).astype(int))
    if f1 > best_f1:
        best_f1, best_thresh = f1, t

print(f"[VAL] Best Threshold: {best_thresh:.2f} | F1: {best_f1:.2f}")




test_prob = model.predict(test_images, verbose=0).flatten()
test_pred = (test_prob > best_thresh).astype(int)

print("\n[TEST] Classification Report (VAL threshold):")
print(classification_report(test_labels, test_pred))
print("[TEST] AUC:", roc_auc_score(test_labels, test_prob))

cm = confusion_matrix(test_labels, test_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix (Test)")
plt.show()

fpr, tpr, _ = roc_curve(test_labels, test_prob)
plt.plot(fpr, tpr, label=f"AUC = {auc(fpr, tpr):.2f}")
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (Test)")
plt.legend()
plt.show()


# Save model, hyperparameters

SAVE_DIR = "C:\\Users\\kikol\\Desktop\\novo"
os.makedirs(SAVE_DIR, exist_ok=True)

model.save(os.path.join(SAVE_DIR, "trained_model_optimized.keras"))

with open(os.path.join(SAVE_DIR, "best_hyperparameters.json"), "w") as f:
    json.dump(best_params, f)

with open(os.path.join(SAVE_DIR, "inference_config.json"), "w") as f:
    json.dump({
        "threshold": float(best_thresh),  
        "resize_width": 440,
        "resize_height": 150,
        "preprocess": "clahe_ycrcb"
    }, f, indent=2)

print(f"All artifacts saved in: {SAVE_DIR}")
