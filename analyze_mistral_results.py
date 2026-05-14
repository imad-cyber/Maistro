"""Analyze Week 2 Mistral results."""

import json
from pathlib import Path

results_file = Path('evaluation/results/optimized/week2_results.json')
with open(results_file) as f:
    results = json.load(f)

print("=" * 80)
print("WEEK 2 MISTRAL RESULTS ANALYSIS")
print("=" * 80)

# Summary stats
summary = results.get('summary', {})
print("\nOVERALL METRICS:")
print(f"  Extraction passed:  {summary.get('extraction_passed', 0)}/8")
print(f"  Extraction rate:    {summary.get('extraction_rate', 0):.1f}%")
print(f"  Execution passed:   {summary.get('execution_passed', 0)}/8")
print(f"  Execution rate:     {summary.get('execution_rate', 0):.1f}%")
print(f"  Overall passed:     {summary.get('overall_passed', 0)}/8")

# By domain
print("\nBY DOMAIN:")
by_domain = summary.get('by_domain', {})
for domain, stats in by_domain.items():
    print(f"\n  {domain.upper()}:")
    print(f"    Total: {stats.get('total', 0)}")
    print(f"    Extraction: {stats.get('extraction_passed', 0)}/{stats.get('total', 0)}")
    print(f"    Execution: {stats.get('execution_passed', 0)}/{stats.get('total', 0)}")
    print(f"    Avg latency: {stats.get('avg_latency_ms', 0):.2f}ms")

# Specific failures
print("\n\nFAILURES ANALYSIS:")
failures = []
for test in results.get('test_results', []):
    if not test.get('extraction_success'):
        failures.append({
            'id': test['id'],
            'domain': test['domain'],
            'type': 'extraction',
            'expected': test['expected_parameters'],
            'extracted': test['extracted_parameters']
        })

if failures:
    for failure in failures:
        print(f"\n  {failure['id']} ({failure['domain']}) - EXTRACTION FAILED:")
        exp_keys = set(failure['expected'].keys()) - {'tool'}
        ext_keys = set(failure['extracted'].keys()) - {'tool'}
        
        print(f"    Missing keys: {exp_keys - ext_keys}")
        print(f"    Extra keys: {ext_keys - exp_keys}")
        
        # Check for corrupted paths
        for key in exp_keys & ext_keys:
            if failure['expected'][key] != failure['extracted'][key]:
                print(f"    Mismatch in '{key}':")
                print(f"      Expected: {failure['expected'][key]}")
                print(f"      Got:      {failure['extracted'][key]}")
else:
    print("  No extraction failures!")

print("\n" + "=" * 80)
