"""Debug Week 2 test failures."""

import json
from pathlib import Path

results_file = Path('evaluation/results/optimized/week2_results.json')
if results_file.exists():
    with open(results_file) as f:
        results = json.load(f)
    
    print("=" * 80)
    print("WEEK 2 TEST FAILURES - DETAILED ANALYSIS")
    print("=" * 80)
    
    # Check failures
    for test in results['test_results']:
        if not test['execution_success']:
            print(f"\n{test['domain'].upper()} Test {test['id']}:")
            print(f"  Extracted params: {test['extracted_parameters']}")
            print(f"  Expected params:  {test['expected_parameters']}")
            print(f"  Errors: {test['errors']}")
            if test.get('tool_output'):
                print(f"  Tool output: {test['tool_output']}")
