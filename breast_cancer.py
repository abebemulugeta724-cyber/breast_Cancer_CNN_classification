# Librarys
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, matthews_corrcoef)

# configrations
FOLDER      = " keep the path that worked in your check"
CLASSES     = ["Normal", "Malignant"]
FLIP_LABELS = True
keras.utils.set_random_seed(42)

# LOAD DATA
data = {"train": ([], []), "val": ([], []), "test": ([], [])}

for f in sorted(os.listdir(FOLDER)):
    if not f.lower().endswith((".png", ".jpg", ".jpeg")):
        continue
    name  = os.path.splitext(f)[0]
    split = name.split("_")[0].rstrip("0123456789")
    lbl   = int(name.split("_")[-1])
    if split in data:
        img = img_to_array(load_img(os.path.join(FOLDER, f), color_mode="grayscale")) / 255.0
        data[split][0].append(img)
        data[split][1].append(1 - lbl if FLIP_LABELS else lbl)

print("Loaded:", {k: len(v[1]) for k, v in data.items()})

(X_tr, y_tr), (X_val, y_val), (X_te, y_te) = [(np.array(X), np.array(y)) for X, y in data.values()]
counts = np.bincount(y_tr)
print("Train counts [Normal, Malignant]:", counts)

# CLASS WEIGHTS  (it produces high values for the minority class )
class_weights = {i: len(y_tr) / (2 * counts[i]) for i in range(2)}

# MODEL installation  (augmentation + 3 conv blocks + dense head)
model = keras.Sequential([
    layers.Input((28, 28, 1)),
    layers.RandomFlip("horizontal"), layers.RandomRotation(0.1), layers.RandomZoom(0.1),
    layers.Conv2D(32, 3, activation="relu", padding="same"),  layers.MaxPooling2D(), layers.Dropout(0.25),
    layers.Conv2D(64, 3, activation="relu", padding="same"),  layers.MaxPooling2D(), layers.Dropout(0.25),
    layers.Conv2D(128, 3, activation="relu", padding="same"), layers.MaxPooling2D(), layers.Dropout(0.25),
    layers.Flatten(), layers.Dense(128, activation="relu"), layers.Dropout(0.5),
    layers.Dense(2, activation="softmax"),
])
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])

# TRAIN  (stops when val loss stops improving and keeps the BEST weights)
stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
hist = model.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=100, batch_size=8,
                 class_weight=class_weights, callbacks=[stop], verbose=2)

# EVALUATE ON TEST SET
proba  = model.predict(X_te)[:, 1]          # probability of Malignant
y_pred = (proba >= 0.5).astype(int)
cm     = confusion_matrix(y_te, y_pred, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()

print(classification_report(y_te, y_pred, target_names=CLASSES))
print(f"Sensitivity (malignant found): {tp / (tp + fn):.3f}")
print(f"Specificity (normal correct):  {tn / (tn + fp):.3f}")
print(f"ROC-AUC: {roc_auc_score(y_te, proba):.3f}   MCC: {matthews_corrcoef(y_te, y_pred):.3f}")

# PLOTS  (training curves, confusion matrix, ROC curve)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
ax[0].plot(hist.history["loss"], label="Train"); ax[0].plot(hist.history["val_loss"], label="Val")
ax[0].set(title="Loss", xlabel="Epoch"); ax[0].legend()

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, ax=ax[1])
ax[1].set(title="Confusion Matrix", xlabel="Predicted", ylabel="True")

fpr, tpr, _ = roc_curve(y_te, proba)
ax[2].plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_te, proba):.3f}"); ax[2].plot([0, 1], [0, 1], "k--")
ax[2].set(title="ROC Curve", xlabel="False Positive Rate", ylabel="True Positive Rate"); ax[2].legend()

plt.tight_layout(); plt.savefig("results.png", dpi=180); plt.show()
