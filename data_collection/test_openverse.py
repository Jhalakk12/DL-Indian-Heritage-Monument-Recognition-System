"""Test Openverse API with different auth methods"""
import requests

API_KEY = "909aa41ddf2115a69a447198b3f49121481e0c6b"
BASE    = "https://api.openverse.org/v1/images/"

print("Test 1: Bearer token")
r = requests.get(BASE, params={"q": "taj mahal", "page_size": 5},
    headers={"Authorization": f"Bearer {API_KEY}"}, timeout=15)
print(f"  Status: {r.status_code}")
try:
    d = r.json()
    print(f"  Count: {d.get('count')}, Results: {len(d.get('results',[]))}")
    if d.get('results'):
        print(f"  First URL: {d['results'][0].get('url','')[:80]}")
except: print(f"  Response: {r.text[:200]}")

print("\nTest 2: Token in header")
r = requests.get(BASE, params={"q": "taj mahal", "page_size": 5},
    headers={"Authorization": f"Token {API_KEY}"}, timeout=15)
print(f"  Status: {r.status_code}")
try:
    d = r.json()
    print(f"  Count: {d.get('count')}, Results: {len(d.get('results',[]))}")
    if d.get('results'):
        print(f"  First URL: {d['results'][0].get('url','')[:80]}")
except: print(f"  Response: {r.text[:200]}")

print("\nTest 3: No auth (anonymous)")
r = requests.get(BASE, params={"q": "taj mahal", "page_size": 5}, timeout=15)
print(f"  Status: {r.status_code}")
try:
    d = r.json()
    print(f"  Count: {d.get('count')}, Results: {len(d.get('results',[]))}")
    if d.get('results'):
        print(f"  First URL: {d['results'][0].get('url','')[:80]}")
except: print(f"  Response: {r.text[:200]}")

print("\nTest 4: client_id param")
r = requests.get(BASE, params={"q": "taj mahal", "page_size": 5, "client_id": API_KEY}, timeout=15)
print(f"  Status: {r.status_code}")
try:
    d = r.json()
    print(f"  Count: {d.get('count')}, Results: {len(d.get('results',[]))}")
    if d.get('results'):
        print(f"  First URL: {d['results'][0].get('url','')[:80]}")
except: print(f"  Response: {r.text[:200]}")
