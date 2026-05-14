"""Run Week 2 agent tests with a single test per domain to save API costs."""

import json
import os
import time
from pathlib import Path
from integrated_system.week2_agent import (
    Week2RadiomicsAgent,
    Week2EDAAgent,
    Week2ClassificationAgent,
    Week2NNUNetAgent,
    Week2RegressionTrainingAgent,
    Week2RegressionInferenceAgent,
)

def load_test_cases():
    """Load ONLY 1 test case per domain to save API costs."""
    test_dir = Path("evaluation/test_cases")
    test_cases = []
    
    for domain_dir in test_dir.iterdir():
        if domain_dir.is_dir() and domain_dir.name.endswith("_tests"):
            # Simply grab the first test randomly from the glob
            for test_file in list(domain_dir.glob("*.json"))[:1]:
                with open(test_file, 'r') as f:
                    test_cases.append(json.load(f))
    
    return sorted(test_cases, key=lambda x: x['id'])

def evaluate_extraction(extracted, expected):
    """Check if extracted parameters match expected."""
    if not extracted:
        return False
    
    for key, expected_value in expected.items():
        if key != "tool":
            if key not in extracted:
                return False
            if extracted[key] != expected_value:
                return False
    
    return True

def main():
    """Run lightweight test suite."""
    print("=" * 80)
    print("LIGHTWEIGHT WEEK 2 AGENT TEST SUITE (1 Test per Domain)")
    print("=" * 80)
    
    agents = {
        "radiomics": Week2RadiomicsAgent(),
        "eda": Week2EDAAgent(),
        "classification": Week2ClassificationAgent(),
        "nnunet": Week2NNUNetAgent(),
        "regression_training": Week2RegressionTrainingAgent(),
        "regression_inference": Week2RegressionInferenceAgent(),
    }
    
    test_cases = load_test_cases()
    print(f"\nLoaded {len(test_cases)} test cases\n")
    
    results = {
        "total_tests": len(test_cases),
        "test_results": [],
    }
    
    extraction_passed = 0
    execution_passed = 0
    
    for test in test_cases:
        domain = test["domain"]
        agent = agents[domain]
        start_time = time.time()
        
        try:
            response = agent.process(test["prompt"], use_llm=True, aggressive_pruning=False)
            latency = time.time() - start_time
            
            extracted_params = response["pipeline"]["decoding"]["extracted_parameters"] if response["pipeline"]["decoding"] else {}
            extraction_success = evaluate_extraction(extracted_params, test["expected_output"])
            execution_success = response["pipeline"]["execution"]["success"] if response["pipeline"]["execution"] else False
            
            if extraction_success:
                extraction_passed += 1
            if execution_success:
                execution_passed += 1
                
            test_result = {
                "id": test["id"],
                "domain": domain,
                "extraction_success": extraction_success,
                "execution_success": execution_success,
                "latency_ms": round(latency * 1000, 2),
                "extracted_parameters": extracted_params,
                "expected_parameters": test["expected_output"],
                "llm_reasoning_preview": response["pipeline"]["llm_reasoning"]["output"] if response["pipeline"]["llm_reasoning"] else None,
                "errors": response["errors"]
            }
            
        except Exception as e:
            test_result = {
                "id": test["id"],
                "domain": domain,
                "extraction_success": False,
                "execution_success": False,
                "error": str(e),
            }
        
        results["test_results"].append(test_result)
        
        ext_status = "[PASS]" if test_result.get("extraction_success") else "[FAIL]"
        exe_status = "[PASS]" if test_result.get("execution_success") else "[FAIL]"
        print(f"E:{ext_status} X:{exe_status} | {test['id']:20} | {domain:15} | {test_result.get('latency_ms', 0):.2f}ms")
    
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total Tests: {len(test_cases)}")
    print(f"Extraction Success: {extraction_passed}/{len(test_cases)}")
    print(f"Execution Success:  {execution_passed}/{len(test_cases)}")
    
    output_dir = Path("evaluation/results/optimized")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "test_week2_results.json"
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
