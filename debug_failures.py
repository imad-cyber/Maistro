"""Debug failing tests."""
import json

results = json.load(open('evaluation/results/optimized/optimized_results_week1.json'))
failed = [t for t in results['test_results'] if not t.get('success')]

print(f"Failed tests ({len(failed)}):\n")
for t in failed:
    print(f"ID: {t['id']}")
    print(f"Prompt: {t['prompt']}")
    print(f"Expected: {t['expected']}")
    print(f"Got:      {t['extracted']}")
    print()
