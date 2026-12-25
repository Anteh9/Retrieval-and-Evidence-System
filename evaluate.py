"""Run test questions against the running API: python evaluate.py"""

import json
import urllib.request

CASES = [
    {"q": "What was allocated to education in the 2025 budget?", "answerable": True},
    {"q": "Who is the best footballer in the world?", "answerable": False},
    {"q": "What did Ghana's budget allocate to a Mars mission?", "answerable": False},
]

passed = 0
for case in CASES:
    request = urllib.request.Request(
        "http://localhost:8000/query",
        json.dumps({"query": case["q"]}).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.load(response)
    answered = bool(result["citations"])
    ok = answered == case["answerable"]
    passed += ok
    print(f"{'PASS' if ok else 'FAIL'} | {case['q']}\n     {result['answer'] or result['message']}")

print(f"\n{passed}/{len(CASES)} answered or refused as expected. Read the answers to check accuracy.")
