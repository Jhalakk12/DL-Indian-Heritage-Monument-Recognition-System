"""
============================================================================
विरासत (Virasat) — Dataset Preparation Script
============================================================================
Merges raw/bing/ images + specific monument images from clean/
into a new training-ready dataset with 11 clean monument-type classes.

Run: python scripts/training/prepare_dataset.py
============================================================================
"""

import os, shutil, json, random
from pathlib import Path

BASE_DIR   = Path(__file__).parent.parent.parent
BING_DIR   = BASE_DIR / "data_collection" / "dataset" / "raw" / "bing"
CLEAN_DIR  = BASE_DIR / "data_collection" / "dataset" / "clean"
OUTPUT_DIR = BASE_DIR / "data_collection" / "dataset" / "training_v2"

# ── 11 final monument-type classes (drop Rock_Cut_Architecture — 0 images) ──
FINAL_CLASSES = [
    "Forts",
    "Temples",
    "Palaces",
    "Mughal_Architecture",
    "Buddhist_and_Jain_Heritage",
    "Colonial_Heritage",
    "Archaeological_Sites",
    "Monuments_and_Memorials",
    "Museums",
    "Stepwells_and_Water_Heritage",
    "Ghats_and_Riverfront",
    "UNESCO_World_Heritage",
]

# ── Specific monument folders from clean/ → target class ────────────────────
CLEAN_MERGE_MAP = {
    "Forts": [
        "Agra_Fort", "Amber_Fort", "Bekal_Fort", "Daulatabad_Fort",
        "Forts_in_India", "Gwalior_Fort", "Gulbarga_Fort", "Jaisalmer",
        "Jaisalmer_Fort", "Jodhpur", "Kangra_Fort", "Raigad_Fort",
        "Rajasthan", "Red_Fort", "Sindhudurg_Fort", "Sinhagad",
    ],
    "Temples": [
        "Badrinath_Temple", "Belur_Math", "Buddhist_temples_in_India",
        "Dravidian_architecture", "Hoysaleswara_Temple",
        "Jagannath_Temple,_Puri", "Jagannath_Temple_Puri",
        "Kamakhya_Temple", "Kashi_Vishwanath_Temple", "Kedarnath_Temple",
        "Khajuraho", "Konark_Sun_Temple", "Lingaraja_Temple",
        "Mosques_in_India", "Rajarani_Temple", "Ranakpur_Jain_temple",
        "Shore_Temple", "Somnath_Temple", "Sun_Temple_Modhera",
        "Tamil_Nadu", "Temples_in_India", "Vittala_Temple",
    ],
    "Mughal_Architecture": [
        "Akbar's_tomb", "Bibi_Ka_Maqbara", "Fatehpur_Sikri",
        "Jama_Masjid_Delhi", "Purana_Qila", "Taj_Mahal",
    ],
    "Palaces": [
        "Chowmahalla_Palace", "City_Palace_Jaipur", "City_Palace_Udaipur",
        "Cooch_Behar_Palace", "Hawa_Mahal", "Mattancherry_Palace",
        "Mysore_Palace", "Orchha", "Udaipur",
    ],
    "Buddhist_and_Jain_Heritage": [
        "Ajanta_Caves", "Bodh_Gaya", "Caves_in_India",
        "Dilwara_Temples", "Ellora_Caves", "Hemis_Monastery",
        "Mahabodhi_Temple", "Palitana", "Rumtek_Monastery",
        "Sanchi", "Sanchi_Stupa", "Sarnath", "Stupas_in_India",
        "Tawang_Monastery",
    ],
    "Colonial_Heritage": [
        "Chhatrapati_Shivaji_Terminus",
        "Victoria_Memorial,_Kolkata", "Victoria_Memorial_Kolkata",
    ],
    "Archaeological_Sites": [
        "Aihole", "Badami", "Badami_cave_temples", "Champaner",
        "Dholavira", "Elephanta_Caves", "Hampi", "Lothal",
        "Mahabalipuram", "Nalanda", "Pattadakal",
        "Rock-cut_architecture_in_India",
    ],
    "Monuments_and_Memorials": [
        "Gateway_of_India", "India_Gate", "Qutb_Minar",
        "Rashtrapati_Bhavan",
    ],
    "Museums": [
        "Indian_Museum", "Museums_in_India", "Salar_Jung_Museum",
    ],
    "Stepwells_and_Water_Heritage": [
        "Chand_Baori", "Ghats_in_India", "Har_Ki_Pauri",
        "Rani_ki_vav", "Stepwells", "Water_tanks_in_India",
    ],
    "Ghats_and_Riverfront": [
        "Varanasi",
    ],
    "UNESCO_World_Heritage": [
        "UNESCO",
    ],
}


def copy_images(src_dir: Path, dst_dir: Path, prefix: str = "") -> int:
    """Copy all images from src_dir to dst_dir. Returns count copied."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for img in src_dir.glob("*"):
        if img.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            # Unique filename to avoid collisions
            new_name = f"{prefix}_{img.name}" if prefix else img.name
            dst = dst_dir / new_name
            # If name collision, add counter
            counter = 0
            while dst.exists():
                counter += 1
                dst = dst_dir / f"{img.stem}_{counter}{img.suffix}"
            shutil.copy2(img, dst)
            count += 1
    return count


def main():
    print("=" * 65)
    print("  विरासत — Dataset Preparation v2.0")
    print("  Building 11-class monument-type training dataset")
    print("=" * 65)
    print()

    # Clean output directory
    if OUTPUT_DIR.exists():
        print(f"Removing existing {OUTPUT_DIR.name}/ ...")
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True)

    total_copied = 0
    class_summary = {}

    for cls in FINAL_CLASSES:
        cls_dir = OUTPUT_DIR / cls
        cls_dir.mkdir(exist_ok=True)
        cls_count = 0

        # 1. Copy from raw/bing/
        bing_src = BING_DIR / cls
        if bing_src.exists():
            n = copy_images(bing_src, cls_dir, prefix="bing")
            cls_count += n
            print(f"  [{cls}] bing: +{n}")

        # 2. Copy from clean/ specific monument folders
        for folder_name in CLEAN_MERGE_MAP.get(cls, []):
            clean_src = CLEAN_DIR / folder_name
            if clean_src.exists():
                n = copy_images(clean_src, cls_dir, prefix=folder_name[:8])
                if n > 0:
                    cls_count += n
                    print(f"  [{cls}] {folder_name}: +{n}")

        class_summary[cls] = cls_count
        total_copied += cls_count
        print(f"  [{cls}] TOTAL: {cls_count} images")
        print()

    # Save class names JSON
    class_names = sorted(class_summary.keys())
    meta = {
        "class_names":  class_names,
        "num_classes":  len(class_names),
        "img_size":     128,
        "model_name":   "Virasat_MobileNetV2_v2",
        "dataset_path": str(OUTPUT_DIR),
        "total_images": total_copied,
    }
    meta_path = BASE_DIR / "models" / "training_v2_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print("=" * 65)
    print("  DATASET SUMMARY")
    print("=" * 65)
    for cls in sorted(class_summary, key=lambda x: -class_summary[x]):
        bar = "#" * (class_summary[cls] // 100)
        print(f"  {class_summary[cls]:5d} | {cls:<35} {bar}")
    print(f"  {'─'*50}")
    print(f"  {total_copied:5d} | TOTAL IMAGES")
    print(f"  {len(class_names):5d} | TOTAL CLASSES")
    print()
    print(f"  Output: {OUTPUT_DIR}")
    print(f"  Metadata: {meta_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
