
import json
import httpx
import time

def run_tests():
    with open("test_cases.json", "r", encoding="utf-8") as f:
        data = json.load(f)
        
    cases = data["cases"]
    print(f"Running {len(cases)} test cases against the local API...")
    
    passed = 0
    
    for case in cases:
        print(f"\n--- Testing {case['id']}: {case['label']} ---")
        
        try:
            resp = httpx.post("http://localhost:8000/analyze-ticket", json=case["input"], timeout=30.0)
            resp.raise_for_status()
            result = resp.json()
            
            expected = case["expected_output"]
            
            # Compare required fields
            mismatches = []
            keys_to_check = ["relevant_transaction_id", "evidence_verdict", "case_type", "severity", "department"]
            for k in keys_to_check:
                if result.get(k) != expected.get(k):
                    mismatches.append(f"{k}: Expected {expected.get(k)}, got {result.get(k)}")
                    
            if mismatches:
                print("? FAILED")
                for m in mismatches:
                    print(f"   {m}")
            else:
                print("? PASSED")
                passed += 1
                
        except Exception as e:
            print(f"? ERROR: {e}")
            if hasattr(e, "response") and e.response:
                print(e.response.text)
                
    print(f"\n=== Result: {passed}/{len(cases)} PASSED ===")

if __name__ == "__main__":
    run_tests()

