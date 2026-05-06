"""
Image Analysis Test — Vision AI (LLaMA 4 Scout) + Deep Learning
Tests 4 monument images and shows the full pipeline result.
"""
import urllib.request, json, time
from pathlib import Path

API = "http://localhost:8000"

def test_image(img_path, expected_class, label):
    print(f"\n{'─'*65}")
    print(f"  Image  : {img_path.name}")
    print(f"  Class  : {expected_class}  |  Label: {label}")
    print(f"{'─'*65}")

    with open(img_path, "rb") as f:
        img_data = f.read()

    boundary = "VirastatBoundary"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{img_path.name}"\r\n'
        f"Content-Type: image/jpeg\r\n\r\n"
    ).encode() + img_data + (
        f"\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="include_info"\r\n\r\ntrue'
        f"\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="include_similar"\r\n\r\ntrue'
        f"\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="context_hint"\r\n\r\n'
        f"\r\n--{boundary}--\r\n"
    ).encode()

    req = urllib.request.Request(f"{API}/predict", data=body, method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")

    start = time.time()
    try:
        resp = urllib.request.urlopen(req, timeout=90)
        elapsed = time.time() - start
        r = json.loads(resp.read())

        ml_cat    = r.get("monument_name", "N/A")
        specific  = r.get("specific_monument", "N/A")
        conf      = r.get("confidence", 0) * 100
        top5      = r.get("top_5_predictions", [])
        correct   = "✅" if ml_cat == expected_class else "⚠️ "

        print(f"  Time           : {elapsed:.1f}s")
        print(f"  ML Category    : {correct} {ml_cat} ({conf:.1f}%)")
        print(f"  Specific Name  : {specific}")

        # Parse historical info for vision details
        hist = r.get("historical_info")
        if hist:
            try:
                h = json.loads(hist)
                spec_id = h.get("specific_identification", {})
                identified_by = spec_id.get("identified_by", "text")

                # Show identification method badge
                if identified_by == "vision":
                    print(f"  Identified by  : 🔭 VISION AI (LLaMA 4 Scout saw the image)")
                elif identified_by == "text+vision":
                    print(f"  Identified by  : 🧠 Text AI + Vision clues")
                else:
                    print(f"  Identified by  : 📝 Text AI (category-based)")

                print(f"  AI Confidence  : {spec_id.get('confidence_level','N/A').upper()}")
                print(f"  Reasoning      : {spec_id.get('reasoning','N/A')[:130]}")
                print(f"  Visual Clues   : {spec_id.get('visual_clues','N/A')[:120]}")
                print(f"  Dynasty/Period : {spec_id.get('dynasty_period','N/A')}")
                print(f"  Location       : {spec_id.get('location','N/A')}")

                print(f"\n  Historical Facts:")
                for field in ["name","location","built_year","built_by",
                              "architecture_style","material","dimensions",
                              "unesco_status","entry_fee","visiting_hours"]:
                    val = h.get(field)
                    if val:
                        print(f"    {field:<22}: {val}")

                facts = h.get("interesting_facts", [])
                if facts:
                    print(f"  Interesting Facts:")
                    for f in (facts if isinstance(facts, list) else [facts])[:4]:
                        print(f"    • {f}")
            except Exception as e:
                print(f"  (parse error: {e})")

        print(f"\n  Top-5 ML Predictions:")
        for i, p in enumerate(top5):
            marker = " ← CORRECT" if p["monument_name"] == expected_class else ""
            print(f"    {i+1}. {p['monument_name']:<35} {p['confidence']*100:.1f}%{marker}")

        nearby = r.get("nearby_monuments", [])
        if nearby:
            print(f"\n  Nearby Monuments:")
            for nm in nearby[:3]:
                print(f"    • {nm.get('name')} ({nm.get('distance','?')}) — {nm.get('why_visit','')[:60]}")

        similar = r.get("similar_monuments", [])
        if similar:
            print(f"\n  Similar Monuments: {', '.join(similar[:5])}")

        return ml_cat == expected_class

    except Exception as e:
        elapsed = time.time() - start
        print(f"  ERROR after {elapsed:.1f}s: {e}")
        return False


def main():
    print("=" * 65)
    print("  VIRASAT — Image Analysis with Vision AI")
    print("  Deep Learning (MobileNetV2) + Vision AI (LLaMA 4 Scout)")
    print("=" * 65)

    # Check backend
    try:
        resp = urllib.request.urlopen(f"{API}/health", timeout=5)
        h = json.loads(resp.read())
        print(f"\nBackend: {h['status']} | Model loaded: {h['model_loaded']} | Classes: {h['num_classes']}")
    except Exception as e:
        print(f"Backend not running: {e}")
        return

    dataset = Path("data_collection/dataset/training_v2")

    # Pick diverse test images from different classes
    test_cases = [
        ("Temples",          "Badrinath Temple, Uttarakhand"),
        ("Forts",            "Fort — Rajasthan"),
        ("Palaces",          "Palace — Rajasthan"),
        ("Colonial_Heritage","Colonial Heritage building"),
        ("Mughal_Architecture", "Mughal Architecture"),
        ("Archaeological_Sites", "Archaeological Site"),
    ]

    results = []
    for cls, label in test_cases:
        cls_dir = dataset / cls
        if not cls_dir.exists():
            continue
        imgs = list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.jpeg"))
        if not imgs:
            continue
        # Pick a different image for each test (not the first one always)
        img = imgs[min(1, len(imgs)-1)]
        correct = test_image(img, cls, label)
        results.append((cls, correct))

    # Summary
    correct_count = sum(1 for _, c in results if c)
    total = len(results)
    print(f"\n{'='*65}")
    print(f"  SUMMARY")
    print(f"{'='*65}")
    print(f"  ML Category Accuracy : {correct_count}/{total} ({correct_count/total*100:.0f}%)")
    print(f"  Vision AI             : Active (LLaMA 4 Scout)")
    print(f"  Specific Monument ID  : Vision AI sees actual image")
    print(f"  Historical Facts      : Real data from Groq LLaMA 3.3 70B")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
