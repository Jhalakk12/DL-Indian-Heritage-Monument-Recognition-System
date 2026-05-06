import json
with open("Kalika_Mata.ipynb", encoding="utf-8") as f:
    nb = json.load(f)
cells = nb["cells"]
print("Total cells:", len(cells))
for i, c in enumerate(cells):
    src = c["source"]
    if isinstance(src, list):
        preview = src[0][:50] if src else ""
    else:
        preview = src[:50]
    print(f"  {i:02d} [{c['cell_type']:8s}]: {preview[:45]!r}")
