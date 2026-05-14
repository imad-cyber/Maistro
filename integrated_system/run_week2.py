"""Run Week 2 agent tests with full pipeline: LLM + Context Pruning + Decoding + Execution."""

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
    AgentRegistry,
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


def evaluate_extraction(extracted, expected):
    """Check if extracted parameters match expected."""
    if not extracted:
        return False
    
    # Compare all expected parameters
    for key, expected_value in expected.items():
        if key != "tool":
            if key not in extracted:
                return False
            if extracted[key] != expected_value:
                return False
    
    return True


def main():
    """Run Week 2 full pipeline test suite."""
    print("=" * 80)
    print("WEEK 2 AGENT TEST SUITE - Full Pipeline")
    print("(LLM Reasoning + Context Pruning + Constrained Decoding + Tool Execution)")
    print("=" * 80)
    
    # Initialize agents
    agents = {
        "radiomics": Week2RadiomicsAgent(),
        "eda": Week2EDAAgent(),
        "classification": Week2ClassificationAgent(),
        "nnunet": Week2NNUNetAgent(),
        "regression_training": Week2RegressionTrainingAgent(),
        "regression_inference": Week2RegressionInferenceAgent(),
    }
    
    # Load test cases
    test_cases = load_test_cases()
    print(f"\nLoaded {len(test_cases)} test cases\n")
    
    results = {
        "week": 2,
        "optimization": "LLM Integration + Context Pruning + Tool Execution",
        "timestamp": time.time(),
        "total_tests": len(test_cases),
        "test_results": [],
        "summary": {}
    }
    
    domain_results = {}
    extraction_passed = 0
    execution_passed = 0
    
    for test in test_cases:
        domain = test["domain"]
        if domain not in domain_results:
            domain_results[domain] = {
                "total": 0,
                "extraction_passed": 0,
                "execution_passed": 0,
                "avg_latency_ms": 0,
                "avg_tokens_pruned": 0
            }
        
        domain_results[domain]["total"] += 1
        
        agent = agents[domain]
        start_time = time.time()
        
        try:
            # Process with full Week 2 pipeline
            response = agent.process(test["prompt"], use_llm=True, aggressive_pruning=False)
            latency = time.time() - start_time
            
            # Evaluate extraction (parameters correctly extracted)
            extracted_params = response["pipeline"]["decoding"]["extracted_parameters"] if response["pipeline"]["decoding"] else {}
            extraction_success = evaluate_extraction(extracted_params, test["expected_output"])
            
            # Evaluate execution (tool ran successfully)
            execution_success = response["pipeline"]["execution"]["success"] if response["pipeline"]["execution"] else False
            
            # Overall success requires both correct extraction AND successful execution
            overall_success = extraction_success and execution_success
            
            if extraction_success:
                extraction_passed += 1
                domain_results[domain]["extraction_passed"] += 1
            
            if execution_success:
                execution_passed += 1
                domain_results[domain]["execution_passed"] += 1
            
            # Extract pruning metrics
            pruning_data = response["pipeline"]["pruning"] or {}
            tokens_pruned = pruning_data.get("reduction_percent", 0)
            
            test_result = {
                "id": test["id"],
                "domain": domain,
                "extraction_success": extraction_success,
                "execution_success": execution_success,
                "overall_success": overall_success,
                "latency_ms": round(latency * 1000, 2),
                "prompt": test["prompt"],
                "pruned_prompt": pruning_data.get("pruned_prompt", ""),
                "tokens_pruned_percent": tokens_pruned,
                "extracted_parameters": extracted_params,
                "expected_parameters": test["expected_output"],
                "tool_output": response["pipeline"]["execution"] if response["pipeline"]["execution"] else {},
                "llm_reasoning_preview": response["pipeline"]["llm_reasoning"]["output"] if response["pipeline"]["llm_reasoning"] else None,
                "errors": response["errors"]
            }
            
            # Update domain averages
            domain_latencies = [r["latency_ms"] for r in results["test_results"] if r.get("domain") == domain]
            domain_results[domain]["avg_latency_ms"] = sum(domain_latencies) / len(domain_latencies) if domain_latencies else 0
            
            domain_pruned = [r["tokens_pruned_percent"] for r in results["test_results"] if r.get("domain") == domain]
            domain_results[domain]["avg_tokens_pruned"] = sum(domain_pruned) / len(domain_pruned) if domain_pruned else 0
            
        except Exception as e:
            test_result = {
                "id": test["id"],
                "domain": domain,
                "extraction_success": False,
                "execution_success": False,
                "overall_success": False,
                "error": str(e),
                "prompt": test["prompt"]
            }
        
        results["test_results"].append(test_result)
        
        # Print status
        extraction_status = "[PASS]" if test_result.get("extraction_success") else "[FAIL]"
        execution_status = "[PASS]" if test_result.get("execution_success") else "[FAIL]"
        print(f"E:{extraction_status} X:{execution_status} | {test['id']:20} | {domain:15} | {test_result.get('latency_ms', 0):.2f}ms")
    
    # Calculate summary statistics
    results["summary"] = {
        "extraction_passed": extraction_passed,
        "extraction_failed": len(test_cases) - extraction_passed,
        "extraction_rate": round(extraction_passed / len(test_cases) * 100, 2) if test_cases else 0,
        "execution_passed": execution_passed,
        "execution_failed": len(test_cases) - execution_passed,
        "execution_rate": round(execution_passed / len(test_cases) * 100, 2) if test_cases else 0,
        "overall_passed": sum(1 for r in results["test_results"] if r.get("overall_success")),
        "by_domain": domain_results
    }
    
    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total Tests: {len(test_cases)}")
    print(f"  Parameter Extraction: {extraction_passed}/{len(test_cases)} ({results['summary']['extraction_rate']:.1f}%)")
    print(f"  Tool Execution:       {execution_passed}/{len(test_cases)} ({results['summary']['execution_rate']:.1f}%)")
    print(f"  Overall Success:      {results['summary']['overall_passed']}/{len(test_cases)}")
    
    print("\n" + "By Domain:".ljust(80))
    print("-" * 80)
    print(f"{'Domain':<15} {'Total':<8} {'Extraction':<15} {'Execution':<15} {'Avg Latency':<15}")
    print("-" * 80)
    
    for domain, counts in domain_results.items():
        ext_rate = (counts["extraction_passed"] / counts["total"] * 100) if counts["total"] > 0 else 0
        exec_rate = (counts["execution_passed"] / counts["total"] * 100) if counts["total"] > 0 else 0
        avg_lat = counts["avg_latency_ms"]
        print(f"{domain:<15} {counts['total']:<8} {ext_rate:.0f}% ({counts['extraction_passed']}/{counts['total']})       {exec_rate:.0f}% ({counts['execution_passed']}/{counts['total']})       {avg_lat:.2f}ms")
    
    # Save results
    output_dir = Path("evaluation/results/optimized")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "week2_results.json"
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "=" * 80)
    print(f"Results saved to: {output_file}")
    print("=" * 80)
    
    return results


if __name__ == "__main__":
    main()
