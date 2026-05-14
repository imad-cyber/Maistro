"""Run baseline agent tests without optimizations."""

import json
import os
import time
from pathlib import Path
from baseline.agent_baseline import (
    BaselineRadiomicAgent,
    BaselineEDAAgent,
    BaselineClassificationAgent,
    BaselineNNUNetAgent,
)

def load_test_cases():
    """Load all test cases from JSON files."""
    test_dir = Path("evaluation/test_cases")
    test_cases = []
    
    for domain_dir in test_dir.iterdir():
        if domain_dir.is_dir() and domain_dir.name.endswith("_tests"):
            for test_file in domain_dir.glob("*.json"):
                with open(test_file, 'r') as f:
                    test_cases.append(json.load(f))
    
    return sorted(test_cases, key=lambda x: x['id'])


def validate_parameters(extracted, expected):
    """Check if extracted parameters match expected."""
    # For baseline, we expect "NOT_EXTRACTED" for all values
    # Success only if exact match to expected output
    if extracted.get("tool") != expected.get("tool"):
        return False
    
    # Check that all required parameters are properly extracted
    for key in expected:
        if key != "tool":
            if key not in extracted or extracted[key] != expected[key]:
                return False
    
    return True


def main():
    """Run baseline test suite."""
    print("=" * 70)
    print("BASELINE AGENT TEST SUITE (No Optimizations)")
    print("=" * 70)
    
    # Load agents
    agents = {
        "radiomics": BaselineRadiomicAgent(),
        "eda": BaselineEDAAgent(),
        "classification": BaselineClassificationAgent(),
        "nnunet": BaselineNNUNetAgent(),
    }
    
    # Load test cases
    test_cases = load_test_cases()
    print(f"\nLoaded {len(test_cases)} test cases\n")
    
    results = {
        "week": 0,
        "optimization": "None (Baseline)",
        "timestamp": time.time(),
        "total_tests": len(test_cases),
        "test_results": [],
        "summary": {}
    }
    
    domain_results = {}
    passed = 0
    
    for test in test_cases:
        domain = test["domain"]
        if domain not in domain_results:
            domain_results[domain] = {"passed": 0, "total": 0}
        
        domain_results[domain]["total"] += 1
        
        agent = agents[domain]
        start_time = time.time()
        
        try:
            extracted = agent.process(test["prompt"])
            latency = time.time() - start_time
            
            success = validate_parameters(extracted, test["expected_output"])
            if success:
                passed += 1
                domain_results[domain]["passed"] += 1
            
            test_result = {
                "id": test["id"],
                "domain": domain,
                "success": success,
                "latency_ms": latency * 1000,
                "extracted": extracted,
                "expected": test["expected_output"],
                "prompt": test["prompt"]
            }
        except Exception as e:
            test_result = {
                "id": test["id"],
                "domain": domain,
                "success": False,
                "error": str(e),
                "prompt": test["prompt"]
            }
        
        results["test_results"].append(test_result)
        
        status = "✓ PASS" if test_result.get("success") else "✗ FAIL"
        print(f"{status} | {test['id']:20} | {domain:15}")
    
    # Summary statistics
    results["summary"] = {
        "total_passed": passed,
        "total_failed": len(test_cases) - passed,
        "success_rate": passed / len(test_cases) if test_cases else 0,
        "by_domain": domain_results
    }
    
    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total: {passed}/{len(test_cases)} passed ({results['summary']['success_rate']*100:.1f}%)")
    for domain, counts in domain_results.items():
        rate = (counts["passed"] / counts["total"] * 100) if counts["total"] > 0 else 0
        print(f"  {domain:15}: {counts['passed']}/{counts['total']} ({rate:.1f}%)")
    
    # Save results
    output_dir = Path("evaluation/results/baseline")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "baseline_results.json"
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {output_file}")
    print("=" * 70)
    
    return results


if __name__ == "__main__":
    main()
