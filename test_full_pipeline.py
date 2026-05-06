"""
Full pipeline test — YouTube + Image Analysis
YouTube: Fort William, Kolkata (https://www.youtube.com/watch?v=BM8OSXq9Aj0)
Image:   Download a test image of a known monument and test prediction
"""
import urllib.request, urllib.parse, json, time, os, sys
from pathlib import Path

API = "http://localhost:8000"

# ─────────────────────────────────────────────────────────────────────────────
# PART 1: YOUTUBE ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def test_youtube():
    URL = "https://www.youtube.com/watch?v=BM8OSXq9Aj0"
    print("=" * 70)
    print("  PART 1: YOUTUBE ANALYSIS")
    print("  Video: Fort William, Kolkata (Colonial Heritage)")
    print("  Duration: ~3 min 20 sec | Views: 68,927")
    print("=" * 70)

    data = urllib.parse.urlencode({
        "youtube_url": URL,
        "fps": "1",
        "max_frames": "90",
        "confidence_threshold": "0.15",
        "video_title": "",
    }).encode("utf-8")

    req = urllib.request.Request(f"{API}/process-youtube", data=data, method="POST")
    req.add_header("Content-Type", "application/x-www-form-urlencoded")

    start = time.time()
    try:
        resp = urllib.request.urlopen(req, timeout=300)
        elapsed = time.time() - start
        result = json.loads(resp.read())

        print(f"\nSUCCESS in {elapsed:.1f}s\n")

        # PRIMARY MONUMENT
        pm = result.get("primary_monument") or {}
        print("─── PRIMARY MONUMENT (AI from video title) ───")
        print(f"  Monument  : {pm.get('primary_monument', 'N/A')}")
        print(f"  Location  : {pm.get('location', 'N/A')}")
        print(f"  Category  : {pm.get('category', 'N/A')}")
        print(f"  Dynasty   : {pm.get('dynasty_period', 'N/A')}")
        print(f"  Confidence: {pm.get('confidence', 'N/A')}")
        print(f"  Reasoning : {pm.get('reasoning', 'N/A')}")

        # VIDEO STATS
        vi = result.get("video_info") or {}
        cd = result.get("confidence_distribution") or {}
        print("\n─── VIDEO ANALYSIS STATS (Deep Learning) ───")
        print(f"  Frames analyzed  : {result.get('total_frames', 0)}")
        print(f"  Detections       : {result.get('detections_count', 0)}")
        print(f"  Scenes detected  : {len(result.get('scenes', []))}")
        print(f"  Journey stops    : {len(result.get('monument_journey', []))}")
        print(f"  Resolution       : {vi.get('resolution', 'N/A')}")
        print(f"  Video duration   : {vi.get('duration_sec', 'N/A')}s")
        print(f"  Avg ML confidence: {round(cd.get('avg', 0)*100, 1)}%")
        print(f"  High/Med/Low     : {cd.get('high',0)} / {cd.get('medium',0)} / {cd.get('low',0)}")

        # ML CATEGORIES
        print("\n─── ML CATEGORIES DETECTED (New 12-class Model) ───")
        for cat, info in list(result.get("monument_summary", {}).items())[:8]:
            if not cat.startswith("_title_"):
                print(f"  {cat:<35} {info['occurrences']:3d} frames  avg {info['avg_confidence']*100:.1f}%")

        # AI INSIGHTS
        ai = result.get("ai_insights") or {}
        print("\n─── AI INSIGHTS (Groq LLaMA 3.3 70B) ───")
        print("VIDEO SUMMARY:")
        print(f"  {ai.get('video_summary', 'N/A')}")
        print("\nKEY HIGHLIGHTS:")
        for h in ai.get("key_highlights", []):
            print(f"  • {h}")
        print(f"\nARCHITECTURE: {ai.get('architecture_style', 'N/A')}")
        print(f"\nCULTURAL SIGNIFICANCE:")
        print(f"  {ai.get('cultural_significance', 'N/A')}")
        print(f"\nVISITOR TIPS:")
        vt = ai.get("visitor_tips", "N/A")
        if isinstance(vt, list):
            for t in vt:
                print(f"  • {t}")
        else:
            print(f"  {vt}")
        print(f"\nEDUCATIONAL VALUE:")
        print(f"  {ai.get('educational_value', 'N/A')}")
        print(f"\nRECOMMENDED FOR: {ai.get('recommended_for', 'N/A')}")

        # HISTORICAL FACTS
        print("\n─── HISTORICAL FACTS (from Groq) ───")
        details = result.get("monument_details") or {}
        for key, d in list(details.items())[:2]:
            if d and isinstance(d, dict) and d.get("name"):
                print(f"  [{key}]")
                for field in ["name","location","built_year","built_by","architecture_style",
                              "material","dimensions","unesco_status","entry_fee",
                              "visiting_hours","annual_visitors","brief_history"]:
                    val = d.get(field)
                    if val:
                        print(f"    {field:<20}: {val}")
                facts = d.get("interesting_facts", [])
                if facts:
                    print("    interesting_facts:")
                    for f in facts:
                        print(f"      * {f}")
                print()

        # JOURNEY TIMELINE
        print("─── MONUMENT JOURNEY TIMELINE ───")
        for stop in result.get("monument_journey", []):
            hl = " ★ KEY" if stop.get("highlight") else ""
            print(f"  Stop {stop['sequence']:2d}{hl}: {stop['title']}")
            print(f"          {stop['start_time']:.0f}s-{stop['end_time']:.0f}s | {stop['aspect']} | {stop['confidence']*100:.0f}%")
            if stop.get("description"):
                print(f"          {stop['description']}")
            print()

        # SPECIFIC IDENTIFICATIONS
        print("─── SPECIFIC MONUMENT IDENTIFICATIONS ───")
        for cat, spec in list(result.get("specific_identifications", {}).items())[:5]:
            if not cat.startswith("_title_"):
                print(f"  {cat} → {spec.get('specific_name')} [{spec.get('confidence_level')}]")
                print(f"    Location: {spec.get('location')} | Dynasty: {spec.get('dynasty_period','N/A')}")

        print(f"\n{'='*70}")
        print(f"  YOUTUBE TOTAL TIME: {elapsed:.1f}s")
        print(f"{'='*70}")
        return True

    except urllib.error.HTTPError as e:
        elapsed = time.time() - start
        body = e.read().decode("utf-8", errors="replace")
        print(f"HTTP ERROR {e.code} after {elapsed:.1f}s: {body[:300]}")
        return False
    except Exception as e:
        elapsed = time.time() - start
        print(f"ERROR after {elapsed:.1f}s: {e}")
        return False


# ─────────────────────────────────────────────────────────────────────────────
# PART 2: IMAGE ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def test_image():
    print("\n" + "=" * 70)
    print("  PART 2: IMAGE ANALYSIS")
    print("  Testing with real monument images from the dataset")
    print("=" * 70)

    # Find test images from the training dataset
    test_cases = []
    dataset = Path("data_collection/dataset/training_v2")

    # Pick one image from each of 4 different classes
    test_classes = ["Forts", "Temples", "Palaces", "Colonial_Heritage"]
    for cls in test_classes:
        cls_dir = dataset / cls
        if cls_dir.exists():
            imgs = list(cls_dir.glob("*.jpg"))[:1] + list(cls_dir.glob("*.jpeg"))[:1]
            if imgs:
                test_cases.append((imgs[0], cls))

    if not test_cases:
        print("No test images found in training_v2 dataset")
        return False

    all_correct = 0
    all_total = 0

    for img_path, expected_class in test_cases:
        print(f"\n─── Testing: {img_path.name} (Expected: {expected_class}) ───")
        start = time.time()

        try:
            with open(img_path, "rb") as f:
                img_data = f.read()

            # Build multipart form data
            boundary = "----VirastatTestBoundary"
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

            resp = urllib.request.urlopen(req, timeout=60)
            elapsed = time.time() - start
            result = json.loads(resp.read())

            ml_category   = result.get("monument_name", "N/A")
            specific_name = result.get("specific_monument", "N/A")
            confidence    = result.get("confidence", 0) * 100
            top5          = result.get("top_5_predictions", [])

            # Check if correct
            correct = ml_category == expected_class
            if correct:
                all_correct += 1
            all_total += 1

            status = "✅ CORRECT" if correct else "⚠️  DIFFERENT"
            print(f"  Status         : {status}")
            print(f"  ML Category    : {ml_category} ({confidence:.1f}%)")
            print(f"  Specific Name  : {specific_name}")
            print(f"  Expected Class : {expected_class}")
            print(f"  Time           : {elapsed:.1f}s")

            print(f"  Top-5 Predictions:")
            for i, p in enumerate(top5):
                marker = " ←" if p["monument_name"] == expected_class else ""
                print(f"    {i+1}. {p['monument_name']:<35} {p['confidence']*100:.1f}%{marker}")

            # Historical info
            hist = result.get("historical_info")
            if hist:
                try:
                    h = json.loads(hist)
                    spec_id = h.get("specific_identification", {})
                    print(f"\n  AI Identification:")
                    print(f"    Specific name  : {spec_id.get('specific_name', 'N/A')}")
                    print(f"    Confidence     : {spec_id.get('confidence_level', 'N/A')}")
                    print(f"    Reasoning      : {spec_id.get('reasoning', 'N/A')[:120]}")
                    print(f"    Visual clues   : {spec_id.get('visual_clues', 'N/A')[:100]}")
                    print(f"    Dynasty/Period : {spec_id.get('dynasty_period', 'N/A')}")
                    print(f"\n  Historical Facts:")
                    for field in ["name","location","built_year","built_by","architecture_style","material","unesco_status","entry_fee"]:
                        val = h.get(field)
                        if val:
                            print(f"    {field:<20}: {val}")
                    facts = h.get("interesting_facts", [])
                    if facts:
                        print("    interesting_facts:")
                        for f in (facts if isinstance(facts, list) else [facts])[:3]:
                            print(f"      * {f}")
                except Exception as e:
                    print(f"  (Could not parse historical info: {e})")

            # Nearby monuments
            nearby = result.get("nearby_monuments", [])
            if nearby:
                print(f"\n  Nearby Monuments:")
                for nm in nearby[:3]:
                    print(f"    • {nm.get('name')} — {nm.get('distance','?')} | {nm.get('why_visit','')[:60]}")

            # Similar monuments
            similar = result.get("similar_monuments", [])
            if similar:
                print(f"\n  Similar Monuments: {', '.join(similar[:5])}")

        except Exception as e:
            elapsed = time.time() - start
            print(f"  ERROR after {elapsed:.1f}s: {e}")

    print(f"\n{'='*70}")
    print(f"  IMAGE ANALYSIS SUMMARY")
    print(f"  Correct ML category: {all_correct}/{all_total} ({all_correct/all_total*100:.0f}%)")
    print(f"  (Note: ML predicts broad category; Groq AI identifies specific monument)")
    print(f"{'='*70}")
    return True


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Check backend
    try:
        resp = urllib.request.urlopen(f"{API}/health", timeout=5)
        health = json.loads(resp.read())
        print(f"Backend: {health.get('status')} | Model: {health.get('model_loaded')} | Classes: {health.get('num_classes')}")
    except Exception as e:
        print(f"Backend not running: {e}")
        sys.exit(1)

    print()
    yt_ok  = test_youtube()
    img_ok = test_image()

    print("\n" + "=" * 70)
    print("  FINAL SUMMARY")
    print("=" * 70)
    print(f"  YouTube Analysis : {'✅ PASS' if yt_ok  else '❌ FAIL'}")
    print(f"  Image Analysis   : {'✅ PASS' if img_ok else '❌ FAIL'}")
    print("=" * 70)
