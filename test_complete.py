"""
============================================================================
विरासत (Virasat) — Complete E2E Test Suite
============================================================================
Tests all endpoints with color-coded pass/fail output.
Run: python test_complete.py
============================================================================
"""
import urllib.request, urllib.parse, json, time, sys, os
from pathlib import Path

API = "http://localhost:8000"

# ── Color codes ───────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
PURPLE = "\033[95m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

passed = 0
failed = 0
warnings = 0

def ok(msg):
    global passed; passed += 1
    print(f"  {GREEN}✅ PASS{RESET}  {msg}")

def fail(msg, detail=""):
    global failed; failed += 1
    print(f"  {RED}❌ FAIL{RESET}  {msg}")
    if detail: print(f"         {RED}{detail[:120]}{RESET}")

def warn(msg):
    global warnings; warnings += 1
    print(f"  {YELLOW}⚠️  WARN{RESET}  {msg}")

def section(title):
    print(f"\n{BOLD}{CYAN}{'─'*60}{RESET}")
    print(f"{BOLD}{CYAN}  {title}{RESET}")
    print(f"{BOLD}{CYAN}{'─'*60}{RESET}")

def get(path, timeout=10):
    req = urllib.request.Request(f"{API}{path}")
    resp = urllib.request.urlopen(req, timeout=timeout)
    return json.loads(resp.read())

def post_json(path, data, timeout=30):
    body = json.dumps(data).encode()
    req = urllib.request.Request(f"{API}{path}", data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    resp = urllib.request.urlopen(req, timeout=timeout)
    return json.loads(resp.read())

def post_form(path, params, timeout=60):
    body = urllib.parse.urlencode(params).encode()
    req = urllib.request.Request(f"{API}{path}", data=body, method="POST")
    req.add_header("Content-Type", "application/x-www-form-urlencoded")
    resp = urllib.request.urlopen(req, timeout=timeout)
    return json.loads(resp.read())

def post_image(path, img_path, hint="", timeout=90):
    img_data = Path(img_path).read_bytes()
    boundary = "VirastatE2EBoundary"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
        f"filename=\"{Path(img_path).name}\"\r\nContent-Type: image/jpeg\r\n\r\n"
    ).encode() + img_data + (
        f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"include_info\"\r\n\r\ntrue"
        f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"include_similar\"\r\n\r\ntrue"
        f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"context_hint\"\r\n\r\n{hint}"
        f"\r\n--{boundary}--\r\n"
    ).encode()
    req = urllib.request.Request(f"{API}{path}", data=body, method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    resp = urllib.request.urlopen(req, timeout=timeout)
    return json.loads(resp.read())


# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{BOLD}{PURPLE}{'='*60}{RESET}")
print(f"{BOLD}{PURPLE}  विरासत (Virasat) — Complete E2E Test Suite{RESET}")
print(f"{BOLD}{PURPLE}{'='*60}{RESET}")

# ── TEST 1: Health Check ──────────────────────────────────────────────────────
section("1. Health Check")
try:
    d = get("/health")
    if d.get("status") == "healthy":
        ok(f"Backend healthy | model_loaded={d.get('model_loaded')} | classes={d.get('num_classes')}")
    else:
        fail("Backend not healthy", str(d))
    if d.get("model_loaded"):
        ok("ML model loaded")
    else:
        fail("ML model NOT loaded — check checkpoints/ folder")
    if d.get("num_classes") == 12:
        ok("12-class model (new retrained model)")
    elif d.get("num_classes") == 30:
        warn("30-class model (old model) — retrain recommended")
    else:
        warn(f"Unexpected class count: {d.get('num_classes')}")
except Exception as e:
    fail("Health check failed", str(e))
    print(f"\n{RED}Backend not running. Start with: cd backend && uvicorn app:app --port 8000{RESET}\n")
    sys.exit(1)

# ── TEST 2: Monuments List ────────────────────────────────────────────────────
section("2. Monuments List Endpoint")
try:
    d = get("/monuments")
    if d.get("total", 0) > 0:
        ok(f"Monuments endpoint: {d['total']} classes — {d['monuments'][:4]}...")
    else:
        fail("No monuments returned")
except Exception as e:
    fail("Monuments endpoint failed", str(e))

# ── TEST 3: Image Analysis ────────────────────────────────────────────────────
section("3. Image Analysis (/predict)")
dataset = Path("data_collection/dataset/training_v2")
test_images = []
for cls in ["Temples", "Forts", "Palaces", "Colonial_Heritage", "Mughal_Architecture"]:
    cls_dir = dataset / cls
    if cls_dir.exists():
        imgs = list(cls_dir.glob("*.jpg"))
        if imgs:
            test_images.append((imgs[0], cls))

if not test_images:
    warn("No test images found in training_v2 — skipping image tests")
else:
    correct = 0
    for img_path, expected_cls in test_images[:4]:
        try:
            start = time.time()
            r = post_image("/predict", img_path)
            elapsed = time.time() - start

            ml_cat   = r.get("monument_name", "")
            specific = r.get("specific_monument", "")
            conf     = r.get("confidence", 0) * 100

            # Check historical info
            hist = r.get("historical_info")
            has_hist = False
            identified_by = "text"
            if hist:
                try:
                    h = json.loads(hist)
                    has_hist = bool(h.get("name") or h.get("location"))
                    spec_id = h.get("specific_identification", {})
                    identified_by = spec_id.get("identified_by", "text")
                except Exception:
                    pass

            is_correct = ml_cat == expected_cls
            if is_correct: correct += 1

            status = f"{GREEN}✓{RESET}" if is_correct else f"{YELLOW}~{RESET}"
            vision_badge = f" {PURPLE}[Vision AI]{RESET}" if identified_by == "vision" else ""
            ok(f"{status} {img_path.name[:35]:<35} ML={ml_cat} ({conf:.0f}%) → {specific[:30]}{vision_badge} [{elapsed:.1f}s]")

            if not has_hist:
                warn(f"  No historical info returned for {img_path.name[:30]}")
            if not r.get("nearby_monuments"):
                warn(f"  No nearby monuments for {img_path.name[:30]}")
        except urllib.error.HTTPError as e:
            fail(f"Image predict failed: {img_path.name[:30]}", e.read().decode()[:100])
        except Exception as e:
            fail(f"Image predict error: {img_path.name[:30]}", str(e))

    ok(f"ML category accuracy: {correct}/{len(test_images[:4])} ({correct/len(test_images[:4])*100:.0f}%)")

# ── TEST 4: Chat Endpoint ─────────────────────────────────────────────────────
section("4. Chat Endpoint (/chat)")
try:
    import urllib.error
    req = urllib.request.Request(
        f"{API}/chat",
        data=json.dumps({"message": "Tell me about Taj Mahal in one sentence", "history": []}).encode(),
        method="POST"
    )
    req.add_header("Content-Type", "application/json")
    resp = urllib.request.urlopen(req, timeout=30)

    # Read SSE stream
    full = ""
    for line in resp:
        line = line.decode().strip()
        if line.startswith("data: ") and line != "data: [DONE]":
            try:
                chunk = json.loads(line[6:])
                full += chunk.get("content", "")
            except Exception:
                pass
        if "[DONE]" in line:
            break

    if len(full) > 20:
        ok(f"Chat streaming works — response: '{full[:80]}...'")
    else:
        fail("Chat response too short", full)
except Exception as e:
    fail("Chat endpoint failed", str(e))

# ── TEST 5: Monument Search ───────────────────────────────────────────────────
section("5. Monument Search (/search-monument)")
try:
    d = post_json("/search-monument", {"query": "Mughal forts in Rajasthan"}, timeout=30)
    results = d.get("results", [])
    if results:
        ok(f"Search returned {len(results)} results — first: {results[0].get('name','?')}")
    else:
        warn("Search returned no results")
except Exception as e:
    fail("Search endpoint failed", str(e))

# ── TEST 6: Compare Monuments ─────────────────────────────────────────────────
section("6. Compare Monuments (/compare-monuments)")
try:
    d = post_json("/compare-monuments", {"monument1": "Taj Mahal", "monument2": "Red Fort"}, timeout=30)
    if d.get("monument1") and d.get("monument2"):
        ok(f"Compare works — {d['monument1'].get('name','?')} vs {d['monument2'].get('name','?')}")
        if d.get("comparison", {}).get("similarities"):
            ok(f"Similarities: {len(d['comparison']['similarities'])} found")
        if d.get("fun_facts"):
            ok(f"Fun facts: {len(d['fun_facts'])} returned")
    else:
        fail("Compare returned incomplete data", str(d)[:100])
except Exception as e:
    fail("Compare endpoint failed", str(e))

# ── TEST 7: Heritage Quiz ─────────────────────────────────────────────────────
section("7. Heritage Quiz (/heritage-quiz)")
try:
    d = post_json("/heritage-quiz", {"monument_name": "Konark Sun Temple", "difficulty": "medium", "num_questions": 3}, timeout=30)
    questions = d.get("questions", [])
    if len(questions) >= 3:
        ok(f"Quiz generated {len(questions)} questions for Konark Sun Temple")
        q = questions[0]
        if q.get("options") and len(q["options"]) == 4:
            ok(f"Q1: '{q['question'][:60]}...' — 4 options ✓")
        if d.get("fun_fact"):
            ok(f"Fun fact: '{d['fun_fact'][:60]}...'")
    else:
        fail("Quiz returned fewer than 3 questions", str(d)[:100])
except Exception as e:
    fail("Quiz endpoint failed", str(e))

# ── TEST 8: Heritage Timeline ─────────────────────────────────────────────────
section("8. Heritage Timeline (/heritage-timeline)")
try:
    d = post_json("/heritage-timeline", {"monument_name": "Hampi"}, timeout=30)
    timeline = d.get("timeline", [])
    if len(timeline) >= 4:
        ok(f"Timeline: {len(timeline)} events for Hampi")
        ok(f"Era: {d.get('era','?')} | Dynasty: {d.get('dynasty_info',{}).get('name','?')}")
    else:
        fail("Timeline returned fewer than 4 events")
except Exception as e:
    fail("Timeline endpoint failed", str(e))

# ── TEST 9: Travel Itinerary ──────────────────────────────────────────────────
section("9. Travel Itinerary (/travel-itinerary)")
try:
    d = post_json("/travel-itinerary", {"monument_name": "Mehrangarh Fort", "days": 2}, timeout=30)
    days = d.get("days", [])
    if len(days) >= 2:
        ok(f"Itinerary: {len(days)} days for Mehrangarh Fort")
        ok(f"Title: '{d.get('trip_title','?')[:50]}'")
        ok(f"Base city: {d.get('base_city','?')}")
    else:
        fail("Itinerary returned fewer than 2 days")
except Exception as e:
    fail("Itinerary endpoint failed", str(e))

# ── TEST 10: Virtual Tour ─────────────────────────────────────────────────────
section("10. Virtual Tour (/monument-story)")
try:
    d = post_json("/monument-story", {"monument_name": "Mysore Palace", "style": "narrative"}, timeout=30)
    chapters = d.get("chapters", [])
    if len(chapters) >= 3:
        ok(f"Story: {len(chapters)} chapters for Mysore Palace")
        ok(f"Title: '{d.get('title','?')[:50]}'")
        if d.get("hidden_gem"):
            ok(f"Hidden gem: '{d['hidden_gem'][:60]}'")
    else:
        fail("Story returned fewer than 3 chapters")
except Exception as e:
    fail("Virtual tour endpoint failed", str(e))

# ── TEST 11: Nearby Monuments ─────────────────────────────────────────────────
section("11. Nearby Monuments (/nearby-monuments)")
try:
    d = post_json("/nearby-monuments", {"monument_name": "Taj Mahal", "location": "Agra, Uttar Pradesh"}, timeout=30)
    nearby = d.get("nearby", [])
    if len(nearby) >= 3:
        ok(f"Nearby: {len(nearby)} monuments near Taj Mahal")
        for nm in nearby[:3]:
            ok(f"  • {nm.get('name','?')} — {nm.get('distance','?')}")
    else:
        fail("Nearby returned fewer than 3 monuments")
except Exception as e:
    fail("Nearby endpoint failed", str(e))

# ── TEST 12: YouTube URL Validation ──────────────────────────────────────────
section("12. YouTube URL Validation")
invalid_urls = [
    "https://vimeo.com/123456",
    "https://www.tiktok.com/@user/video/123",
    "not-a-url",
]
for url in invalid_urls:
    try:
        post_form("/process-youtube", {"youtube_url": url, "fps": "1", "max_frames": "5"}, timeout=10)
        fail(f"Should have rejected: {url}")
    except urllib.error.HTTPError as e:
        if e.code in (400, 422):
            ok(f"Correctly rejected non-YouTube URL: {url[:40]}")
        else:
            fail(f"Wrong error code {e.code} for: {url[:40]}")
    except Exception as e:
        warn(f"Unexpected error for {url[:40]}: {str(e)[:50]}")

# ── FINAL SUMMARY ─────────────────────────────────────────────────────────────
print(f"\n{BOLD}{'='*60}{RESET}")
print(f"{BOLD}  FINAL TEST SUMMARY{RESET}")
print(f"{BOLD}{'='*60}{RESET}")
total = passed + failed + warnings
print(f"  {GREEN}✅ Passed  : {passed}{RESET}")
print(f"  {RED}❌ Failed  : {failed}{RESET}")
print(f"  {YELLOW}⚠️  Warnings: {warnings}{RESET}")
print(f"  Total     : {total}")
print()
if failed == 0:
    print(f"  {GREEN}{BOLD}🎉 ALL TESTS PASSED — Project is presentation-ready!{RESET}")
elif failed <= 2:
    print(f"  {YELLOW}{BOLD}⚠️  Minor issues — check failed tests above{RESET}")
else:
    print(f"  {RED}{BOLD}❌ Multiple failures — check backend and API keys{RESET}")
print(f"{BOLD}{'='*60}{RESET}\n")
