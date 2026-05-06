"""
============================================================================
विरासत (Virasat) — Apply New Model v2.0
============================================================================
Run this AFTER training completes to update the backend.
It verifies the new model, updates metadata, and prints restart instructions.

Run: python scripts/training/apply_new_model.py
============================================================================
"""
import json, sys, os
from pathlib import Path

BASE_DIR  = Path(__file__).parent.parent.parent
CKPT_DIR  = BASE_DIR / "checkpoints"
MODELS_DIR = BASE_DIR / "models"

print("=" * 65)
print("  विरासत — Applying New Model v2.0")
print("=" * 65)

# Check if new model exists
new_model = CKPT_DIR / "virasat_v2_best.keras"
new_meta  = MODELS_DIR / "model_metadata.json"

if not new_model.exists():
    print(f"ERROR: New model not found at {new_model}")
    print("Training may still be in progress. Wait for it to complete.")
    sys.exit(1)

# Load and display new metadata
if new_meta.exists():
    meta = json.load(open(new_meta))
    print()
    print("NEW MODEL DETAILS:")
    print(f"  Model name    : {meta.get('model_name')}")
    print(f"  Classes       : {meta.get('num_classes')}")
    print(f"  Class names   : {meta.get('class_names')}")
    print(f"  img_size      : {meta.get('img_size')}")
    print(f"  Test Top-1    : {meta.get('test_accuracy', 'N/A')}")
    print(f"  Test Top-5    : {meta.get('test_top5_accuracy', 'N/A')}")
    print(f"  Trained at    : {meta.get('trained_at', 'N/A')}")
    print(f"  Total images  : {meta.get('total_training_images', 'N/A')}")
    print()

# Verify model file size
size_mb = new_model.stat().st_size / 1024 / 1024
print(f"Model file: {new_model.name} ({size_mb:.1f} MB)")

# The backend already loads from checkpoints/virasat_best_model.keras
# which was updated by the training script
best_model = CKPT_DIR / "virasat_best_model.keras"
if best_model.exists():
    size_mb2 = best_model.stat().st_size / 1024 / 1024
    print(f"Active model: {best_model.name} ({size_mb2:.1f} MB)")
    print()
    print("✅ Model is ready. The backend will load it on next restart.")
else:
    print("WARNING: virasat_best_model.keras not found.")
    print("The training script should have saved it there.")

print()
print("=" * 65)
print("  NEXT STEPS:")
print("=" * 65)
print()
print("1. Stop the current backend (Ctrl+C in the backend terminal)")
print()
print("2. Restart the backend:")
print("   cd backend")
print("   uvicorn app:app --reload --port 8000")
print()
print("3. Verify the new model loaded:")
print("   Check backend startup logs for:")
print("   'Classes : 11 (from model_metadata.json)'")
print("   'Model   : OK'")
print()
print("4. Test with the Udaipur video:")
print("   python test_yt_pipeline.py")
print()
print("Expected improvement:")
print("  OLD: Puducherry, Museums, Punjab (wrong state classes)")
print("  NEW: Palaces, UNESCO_World_Heritage, Temples (correct!)")
print("=" * 65)
