"""
============================================================================
विरासत (Virasat) — Model Training v2.0
============================================================================
Trains MobileNetV2 on the new 11-class monument-type dataset.
Uses two-phase training:
  Phase 1: Frozen backbone — train classifier head only (fast)
  Phase 2: Fine-tune top layers — improve accuracy

Run: python scripts/training/train_virasat_v2.py
============================================================================
"""

import os, sys, json, time
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

BASE_DIR     = Path(__file__).parent.parent.parent
DATASET_DIR  = BASE_DIR / "data_collection" / "dataset" / "training_v2"
MODELS_DIR   = BASE_DIR / "models"
CKPT_DIR     = BASE_DIR / "checkpoints"
LOGS_DIR     = BASE_DIR / "logs"

MODELS_DIR.mkdir(exist_ok=True)
CKPT_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# ── Hyperparameters ───────────────────────────────────────────────────────────
IMG_SIZE     = 128
BATCH_SIZE   = 32
PHASE1_EPOCHS = 20   # frozen backbone
PHASE2_EPOCHS = 15   # fine-tune
LR_PHASE1    = 1e-3
LR_PHASE2    = 1e-4

print("=" * 65)
print("  विरासत — Model Training v2.0")
print("  11-class monument-type classification")
print("=" * 65)

# ── Verify dataset ────────────────────────────────────────────────────────────
if not DATASET_DIR.exists():
    print(f"ERROR: Dataset not found at {DATASET_DIR}")
    print("Run prepare_dataset.py first!")
    sys.exit(1)

class_dirs = sorted([d for d in DATASET_DIR.iterdir() if d.is_dir()])
CLASS_NAMES = [d.name for d in class_dirs]
NUM_CLASSES = len(CLASS_NAMES)

print(f"\nDataset: {DATASET_DIR}")
print(f"Classes: {NUM_CLASSES}")
for cls in CLASS_NAMES:
    imgs = list((DATASET_DIR / cls).glob("*.jpg")) + \
           list((DATASET_DIR / cls).glob("*.jpeg")) + \
           list((DATASET_DIR / cls).glob("*.png"))
    print(f"  {len(imgs):5d} | {cls}")

print()

# ── Import TensorFlow ─────────────────────────────────────────────────────────
print("Loading TensorFlow...")
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

print(f"TensorFlow: {tf.__version__}")
print(f"GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")
print()

# ── Data pipeline ─────────────────────────────────────────────────────────────
AUTOTUNE = tf.data.AUTOTUNE

def load_and_preprocess(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    img = tf.cast(img, tf.float32) / 255.0
    return img, label

def augment(img, label):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, 0.15)
    img = tf.image.random_contrast(img, 0.85, 1.15)
    img = tf.image.random_saturation(img, 0.85, 1.15)
    img = tf.image.random_hue(img, 0.05)
    # Random crop and resize
    img = tf.image.resize_with_crop_or_pad(img, IMG_SIZE + 16, IMG_SIZE + 16)
    img = tf.image.random_crop(img, [IMG_SIZE, IMG_SIZE, 3])
    img = tf.clip_by_value(img, 0.0, 1.0)
    return img, label

# Collect all image paths and labels
all_paths, all_labels = [], []
for label_idx, cls in enumerate(CLASS_NAMES):
    cls_dir = DATASET_DIR / cls
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.webp"]:
        for img_path in cls_dir.glob(ext):
            all_paths.append(str(img_path))
            all_labels.append(label_idx)

total = len(all_paths)
print(f"Total images found: {total}")

# Shuffle
combined = list(zip(all_paths, all_labels))
import random
random.seed(42)
random.shuffle(combined)
all_paths, all_labels = zip(*combined)
all_paths  = list(all_paths)
all_labels = list(all_labels)

# Split 80/10/10
n_train = int(total * 0.80)
n_val   = int(total * 0.10)

train_paths  = all_paths[:n_train]
train_labels = all_labels[:n_train]
val_paths    = all_paths[n_train:n_train + n_val]
val_labels   = all_labels[n_train:n_train + n_val]
test_paths   = all_paths[n_train + n_val:]
test_labels  = all_labels[n_train + n_val:]

print(f"Train: {len(train_paths)} | Val: {len(val_paths)} | Test: {len(test_paths)}")
print()

def make_dataset(paths, labels, augment_data=False, batch_size=BATCH_SIZE):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(load_and_preprocess, num_parallel_calls=AUTOTUNE)
    if augment_data:
        ds = ds.map(augment, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    return ds

train_ds = make_dataset(train_paths, train_labels, augment_data=True)
val_ds   = make_dataset(val_paths,   val_labels,   augment_data=False)
test_ds  = make_dataset(test_paths,  test_labels,  augment_data=False)

# ── Build model ───────────────────────────────────────────────────────────────
print("Building MobileNetV2 model...")

base_model = keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet",
    pooling="avg",
)
base_model.trainable = False  # Phase 1: frozen

inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = base_model(inputs, training=False)
x = layers.Dropout(0.3)(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = keras.Model(inputs, outputs)
model.summary(line_length=80)
print()

# ── Phase 1: Train classifier head ───────────────────────────────────────────
print("=" * 65)
print("  PHASE 1: Training classifier head (backbone frozen)")
print(f"  Epochs: {PHASE1_EPOCHS} | LR: {LR_PHASE1} | Batch: {BATCH_SIZE}")
print("=" * 65)

model.compile(
    optimizer=keras.optimizers.Adam(LR_PHASE1),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy", keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5_acc")],
)

ckpt_p1 = str(CKPT_DIR / "virasat_v2_phase1_best.keras")
callbacks_p1 = [
    keras.callbacks.ModelCheckpoint(
        ckpt_p1, monitor="val_accuracy", save_best_only=True, verbose=1
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
    ),
    keras.callbacks.CSVLogger(str(LOGS_DIR / "virasat_v2_phase1.csv")),
]

t0 = time.time()
history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=PHASE1_EPOCHS,
    callbacks=callbacks_p1,
    verbose=1,
)
p1_time = time.time() - t0
print(f"\nPhase 1 done in {p1_time/60:.1f} min")
print(f"Best val accuracy: {max(history1.history['val_accuracy']):.4f}")
print()

# ── Phase 2: Fine-tune top layers ─────────────────────────────────────────────
print("=" * 65)
print("  PHASE 2: Fine-tuning top 40 layers")
print(f"  Epochs: {PHASE2_EPOCHS} | LR: {LR_PHASE2}")
print("=" * 65)

# Unfreeze top 40 layers of backbone
base_model.trainable = True
for layer in base_model.layers[:-40]:
    layer.trainable = False

trainable_count = sum(1 for l in base_model.layers if l.trainable)
print(f"Trainable backbone layers: {trainable_count}/{len(base_model.layers)}")

model.compile(
    optimizer=keras.optimizers.Adam(LR_PHASE2),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy", keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5_acc")],
)

ckpt_p2 = str(CKPT_DIR / "virasat_v2_best.keras")
callbacks_p2 = [
    keras.callbacks.ModelCheckpoint(
        ckpt_p2, monitor="val_accuracy", save_best_only=True, verbose=1
    ),
    keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=7, restore_best_weights=True, verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1
    ),
    keras.callbacks.CSVLogger(str(LOGS_DIR / "virasat_v2_phase2.csv")),
]

t0 = time.time()
history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=PHASE2_EPOCHS,
    callbacks=callbacks_p2,
    verbose=1,
)
p2_time = time.time() - t0
print(f"\nPhase 2 done in {p2_time/60:.1f} min")
print(f"Best val accuracy: {max(history2.history['val_accuracy']):.4f}")
print()

# ── Evaluate on test set ──────────────────────────────────────────────────────
print("=" * 65)
print("  EVALUATING ON TEST SET")
print("=" * 65)

# Load best model
best_model = keras.models.load_model(ckpt_p2)
test_results = best_model.evaluate(test_ds, verbose=1)
test_loss     = test_results[0]
test_acc      = test_results[1]
test_top5_acc = test_results[2]

print(f"\nTest Loss     : {test_loss:.4f}")
print(f"Test Top-1 Acc: {test_acc*100:.2f}%")
print(f"Test Top-5 Acc: {test_top5_acc*100:.2f}%")
print()

# ── Save final model + metadata ───────────────────────────────────────────────
print("Saving final model...")

# Save to checkpoints (backend auto-loads from here)
final_path = CKPT_DIR / "virasat_best_model.keras"
best_model.save(str(final_path))
print(f"Model saved: {final_path}")

# Also save .h5 for compatibility
final_h5 = CKPT_DIR / "virasat_best_model.h5"
best_model.save(str(final_h5))
print(f"Model saved: {final_h5}")

# Update model_metadata.json — backend reads this for class names
metadata = {
    "model_name":   "Virasat_MobileNetV2_v2",
    "class_names":  CLASS_NAMES,
    "num_classes":  NUM_CLASSES,
    "img_size":     IMG_SIZE,
    "trained_at":   time.strftime("%Y-%m-%d %H:%M:%S"),
    "test_accuracy": round(test_acc, 4),
    "test_top5_accuracy": round(test_top5_acc, 4),
    "total_training_images": total,
    "phase1_best_val_acc": round(max(history1.history["val_accuracy"]), 4),
    "phase2_best_val_acc": round(max(history2.history["val_accuracy"]), 4),
}
meta_path = MODELS_DIR / "model_metadata.json"
with open(meta_path, "w") as f:
    json.dump(metadata, f, indent=2)
print(f"Metadata saved: {meta_path}")

# Save class names separately for compatibility
cls_path = LOGS_DIR / "class_names.json"
with open(cls_path, "w") as f:
    json.dump(CLASS_NAMES, f, indent=2)
print(f"Class names saved: {cls_path}")

print()
print("=" * 65)
print("  TRAINING COMPLETE")
print("=" * 65)
print(f"  Classes       : {NUM_CLASSES}")
print(f"  Total images  : {total}")
print(f"  Test Top-1    : {test_acc*100:.2f}%")
print(f"  Test Top-5    : {test_top5_acc*100:.2f}%")
print(f"  Total time    : {(p1_time+p2_time)/60:.1f} min")
print(f"  Model         : {final_path}")
print("=" * 65)
print()
print("Restart the backend to load the new model:")
print("  cd backend && uvicorn app:app --reload --port 8000")
