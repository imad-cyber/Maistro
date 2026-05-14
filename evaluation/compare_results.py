"""Compare baseline vs optimized results."""

import json
from pathlib import Path


def main():
    """Generate comparison report."""
    baseline_file = Path("evaluation/results/baseline/baseline_results.json")
    optimized_file = Path("evaluation/results/optimized/optimized_results_week1.json")
    
    if not baseline_file.exists() or not optimized_file.exists():
        print("⚠️  Result files not yet generated. Running tests first...")
        return
    
    with open(baseline_file, 'r') as f:
        baseline = json.load(f)
    
    with open(optimized_file, 'r') as f:
        optimized = json.load(f)
    
    print("\n" + "=" * 80)
    print("WEEK 1 COMPARISON: BASELINE vs OPTIMIZED (Constrained Decoding)")
    print("=" * 80)
    
    # Overall comparison
    baseline_rate = baseline['summary']['success_rate'] * 100
    optimized_rate = optimized['summary']['success_rate'] * 100
    improvement = optimized_rate - baseline_rate
    
    print(f"\nOVERALL PERFORMANCE:")
    print(f"  Baseline:  {baseline['summary']['total_passed']}/{baseline['total_tests']} ({baseline_rate:.1f}%)")
    print(f"  Optimized: {optimized['summary']['total_passed']}/{optimized['total_tests']} ({optimized_rate:.1f}%)")
    print(f"  → Improvement: +{improvement:.1f}% ({optimized['summary']['total_passed'] - baseline['summary']['total_passed']} additional tests)")
    
    # Domain breakdown
    print(f"\nDOMAIN BREAKDOWN:")
    print(f"{'Domain':<15} {'Baseline':<20} {'Optimized':<20} {'Improvement':<15}")
    print("-" * 70)
    
    for domain in ['radiomics', 'eda', 'classification', 'nnunet']:
        base_domain = baseline['summary']['by_domain'].get(domain, {})
        opt_domain = optimized['summary']['by_domain'].get(domain, {})
        
        base_passed = base_domain.get('passed', 0)
        base_total = base_domain.get('total', 0)
        base_rate = (base_passed / base_total * 100) if base_total > 0 else 0
        
        opt_passed = opt_domain.get('passed', 0)
        opt_total = opt_domain.get('total', 0)
        opt_rate = (opt_passed / opt_total * 100) if opt_total > 0 else 0
        
        improvement = opt_rate - base_rate
        
        print(f"{domain:<15} {base_passed}/{base_total} ({base_rate:.1f}%)     {opt_passed}/{opt_total} ({opt_rate:.1f}%)     +{improvement:.1f}%")
    
    # Save comparison
    comparison = {
        "baseline": {
            "success_rate": baseline_rate,
            "passed": baseline['summary']['total_passed'],
            "total": baseline['total_tests'],
            "by_domain": baseline['summary']['by_domain']
        },
        "optimized": {
            "success_rate": optimized_rate,
            "passed": optimized['summary']['total_passed'],
            "total": optimized['total_tests'],
            "by_domain": optimized['summary']['by_domain']
        },
        "improvement": {
            "percentage_points": improvement,
            "additional_passed": optimized['summary']['total_passed'] - baseline['summary']['total_passed']
        }
    }
    
    comparison_file = Path("evaluation/results/comparison_week1.json")
    with open(comparison_file, 'w') as f:
        json.dump(comparison, f, indent=2)
    
    print(f"\nComparison saved to: {comparison_file}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
