"""
Test the YouTube pipeline with the Udaipur video.
Run: python test_yt_pipeline.py
"""
import urllib.request, urllib.parse, json, time

URL = "https://www.youtube.com/watch?v=AZSTUzoGBPE"
API = "http://localhost:8000/process-youtube"

data = urllib.parse.urlencode({
    "youtube_url": URL,
    "fps": "1",
    "max_frames": "90",
    "confidence_threshold": "0.15",
    "video_title": "",
}).encode("utf-8")

print("=" * 70)
print("  VIRASAT — YouTube Pipeline Test")
print("  Video: Udaipur City Palace | Pichola Lake | Karni Mata Temple")
print("  Duration: ~33 minutes | Views: 388,131")
print("=" * 70)
print()

start = time.time()
req = urllib.request.Request(API, data=data, method="POST")
req.add_header("Content-Type", "application/x-www-form-urlencoded")

try:
    resp = urllib.request.urlopen(req, timeout=300)
    elapsed = time.time() - start
    result = json.loads(resp.read())

    print(f"SUCCESS in {elapsed:.1f}s")
    print()

    # PRIMARY MONUMENT
    pm = result.get("primary_monument") or {}
    print("=== PRIMARY MONUMENT (from video title) ===")
    print("  Monument  :", pm.get("primary_monument", "N/A"))
    print("  Location  :", pm.get("location", "N/A"))
    print("  Category  :", pm.get("category", "N/A"))
    print("  Dynasty   :", pm.get("dynasty_period", "N/A"))
    print("  Confidence:", pm.get("confidence", "N/A"))
    print("  Reasoning :", pm.get("reasoning", "N/A"))
    print()

    # VIDEO STATS
    vi = result.get("video_info") or {}
    cd = result.get("confidence_distribution") or {}
    print("=== VIDEO ANALYSIS STATS ===")
    print("  Frames analyzed :", result.get("total_frames", 0))
    print("  Detections       :", result.get("detections_count", 0))
    print("  Scenes detected  :", len(result.get("scenes", [])))
    print("  Journey stops    :", len(result.get("monument_journey", [])))
    print("  Resolution       :", vi.get("resolution", "N/A"))
    print("  Video duration   :", vi.get("duration_sec", "N/A"), "s")
    print("  Conf High/Med/Low:", cd.get("high",0), "/", cd.get("medium",0), "/", cd.get("low",0))
    print("  Avg confidence   :", round(cd.get("avg", 0) * 100, 1), "%")
    print()

    # ML CATEGORIES
    print("=== ML CATEGORIES DETECTED ===")
    for cat, info in list(result.get("monument_summary", {}).items())[:8]:
        if not cat.startswith("_title_"):
            occ = info.get("occurrences", 0)
            avg = info.get("avg_confidence", 0) * 100
            print(f"  {cat}: {occ} frames, avg {avg:.1f}%")
    print()

    # AI INSIGHTS
    ai = result.get("ai_insights") or {}
    print("=== AI INSIGHTS ===")
    print("VIDEO SUMMARY:")
    print(" ", ai.get("video_summary", "N/A"))
    print()
    print("KEY HIGHLIGHTS:")
    for h in ai.get("key_highlights", []):
        print("  -", h)
    print()
    print("ARCHITECTURE STYLE:")
    print(" ", ai.get("architecture_style", "N/A"))
    print()
    print("CULTURAL SIGNIFICANCE:")
    print(" ", ai.get("cultural_significance", "N/A"))
    print()
    print("VISITOR TIPS:")
    print(" ", ai.get("visitor_tips", "N/A"))
    print()
    print("EDUCATIONAL VALUE:")
    print(" ", ai.get("educational_value", "N/A"))
    print()
    print("RECOMMENDED FOR:")
    print(" ", ai.get("recommended_for", "N/A"))
    print()

    # MONUMENT DETAILS
    print("=== MONUMENT DETAILS (Historical Facts from Groq) ===")
    details = result.get("monument_details") or {}
    for key, d in list(details.items())[:2]:
        if d and isinstance(d, dict):
            print(f"[{key}]")
            print("  Name            :", d.get("name", "N/A"))
            print("  Location        :", d.get("location", "N/A"))
            print("  Built           :", d.get("built_year", "N/A"))
            print("  Built by        :", d.get("built_by", "N/A"))
            print("  Architecture    :", d.get("architecture_style", "N/A"))
            print("  Material        :", d.get("material", "N/A"))
            print("  Dimensions      :", d.get("dimensions", "N/A"))
            print("  UNESCO          :", d.get("unesco_status", "N/A"))
            print("  Entry fee       :", d.get("entry_fee", "N/A"))
            print("  Visiting hours  :", d.get("visiting_hours", "N/A"))
            print("  Annual visitors :", d.get("annual_visitors", "N/A"))
            print("  Brief history   :", d.get("brief_history", "N/A"))
            facts = d.get("interesting_facts", [])
            if facts:
                print("  Interesting facts:")
                for f in facts:
                    print("    *", f)
            print()

    # JOURNEY STOPS
    print("=== MONUMENT JOURNEY TIMELINE ===")
    for stop in result.get("monument_journey", []):
        hl = " ★ KEY MOMENT" if stop.get("highlight") else ""
        print(f"  Stop {stop['sequence']:2d}: {stop['title']}{hl}")
        print(f"          Time: {stop['start_time']:.0f}s - {stop['end_time']:.0f}s | Aspect: {stop['aspect']} | Conf: {stop['confidence']*100:.0f}%")
        if stop.get("description"):
            print(f"          {stop['description']}")
        print()

    # SPECIFIC IDENTIFICATIONS
    print("=== SPECIFIC MONUMENT IDENTIFICATIONS (per ML category) ===")
    for cat, spec in list(result.get("specific_identifications", {}).items())[:6]:
        if not cat.startswith("_title_"):
            print(f"  {cat} -> {spec.get('specific_name')} [{spec.get('confidence_level')}]")
            print(f"    Location: {spec.get('location')} | Dynasty: {spec.get('dynasty_period','N/A')}")
            print(f"    Reasoning: {spec.get('reasoning','N/A')[:120]}")
            print()

    print("=" * 70)
    print(f"  TOTAL TIME: {elapsed:.1f} seconds")
    print("=" * 70)

except urllib.error.HTTPError as e:
    elapsed = time.time() - start
    body = e.read().decode("utf-8", errors="replace")
    print(f"HTTP ERROR {e.code} after {elapsed:.1f}s")
    try:
        err = json.loads(body)
        print("Detail:", err.get("detail", body))
    except Exception:
        print(body[:500])
except Exception as e:
    elapsed = time.time() - start
    print(f"ERROR after {elapsed:.1f}s: {e}")
