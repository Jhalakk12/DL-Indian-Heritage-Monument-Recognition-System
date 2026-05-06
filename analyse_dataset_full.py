"""Full dataset analysis for Virasat project."""
import json, os
from pathlib import Path

# Load model metadata
meta = json.load(open('models/model_metadata.json'))
classes = meta['class_names']
print('=== MODEL METADATA ===')
print('Model name    :', meta.get('model_name'))
print('Num classes   :', meta.get('num_classes'))
print('img_size      :', meta.get('img_size'))
print('Classes       :', classes)
print()

# Analyse dataset
dataset_path = Path('data_collection/dataset/clean')
print('=== DATASET ANALYSIS ===')
class_counts = {}
total_images = 0
for cls_dir in sorted(dataset_path.iterdir()):
    if cls_dir.is_dir():
        imgs = (list(cls_dir.glob('*.jpg')) + list(cls_dir.glob('*.jpeg')) +
                list(cls_dir.glob('*.png')) + list(cls_dir.glob('*.webp')))
        class_counts[cls_dir.name] = len(imgs)
        total_images += len(imgs)

print(f'Total images  : {total_images}')
print(f'Total folders : {len(class_counts)}')
print()

# Separate model classes vs non-model folders
in_model = {k: v for k, v in class_counts.items() if k in classes}
not_in_model = {k: v for k, v in class_counts.items() if k not in classes}

print('--- CLASSES IN MODEL (sorted by image count) ---')
for cls, cnt in sorted(in_model.items(), key=lambda x: -x[1]):
    bar = '#' * (cnt // 10)
    print(f'  {cnt:4d} | {cls:<45} {bar}')

print()
print('--- FOLDERS NOT IN MODEL (145 raw categories) ---')
for cls, cnt in sorted(not_in_model.items(), key=lambda x: -x[1])[:30]:
    print(f'  {cnt:4d} | {cls}')

print()
print('=== PROBLEM ANALYSIS ===')
print('Geographic state classes (wrong for monument identification):')
geo_classes = [c for c in classes if c in [
    'Puducherry','Punjab','Haryana','Manipur','Meghalaya','Nagaland',
    'Sikkim','Arunanchal_Pradesh','Ladakh','Kerela','Karnataka',
    'Chandigarh','Odisha','Madhya_Pradesh','Delhi',
    'Andaman_and_Nicobar_Islands','Dadra_and_Nagar_Haveli_and_Daman_and_Diu',
    'Jammu_and_Kashmir'
]]
monument_classes = [c for c in classes if c not in geo_classes]
print(f'  Geographic/state classes: {len(geo_classes)} -> {geo_classes}')
print(f'  Monument-type classes   : {len(monument_classes)} -> {monument_classes}')
print()
print('Image counts for geographic classes:')
for c in geo_classes:
    cnt = in_model.get(c, 0)
    print(f'  {cnt:4d} imgs | {c}')
print()
print('Image counts for monument-type classes:')
for c in monument_classes:
    cnt = in_model.get(c, 0)
    print(f'  {cnt:4d} imgs | {c}')
