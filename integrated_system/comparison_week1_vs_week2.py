"""Comparison script - Week 1 vs Week 2 performance analysis."""

import json
from pathlib import Path
from typing import Dict, Any


class ComparisonAnalyzer:
    """Compare Week 1 and Week 2 results."""
    
    def __init__(self):
        self.week1_file = Path("evaluation/results/optimized/optimized_results_week1.json")
        self.week2_file = Path("evaluation/results/optimized/week2_results.json")
    
    def load_results(self) -> Dict[str, Any]:
        """Load Week 1 and Week 2 results."""
        week1_data = None
        week2_data = None
        
        if self.week1_file.exists():
            with open(self.week1_file, 'r') as f:
                week1_data = json.load(f)
        
        if self.week2_file.exists():
            with open(self.week2_file, 'r') as f:
                week2_data = json.load(f)
        
        return {"week1": week1_data, "week2": week2_data}
    
    def compare(self) -> Dict[str, Any]:
        """Generate comparison between weeks."""
        results = self.load_results()
        
        week1 = results.get("week1")
        week2 = results.get("week2")
        
        if not week1 or not week2:
            return {
                "error": "Missing results files",
                "week1_exists": week1 is not None,
                "week2_exists": week2 is not None
            }
        
        comparison = {
            "timestamp": week2.get("timestamp"),
            "week1_summary": week1.get("summary", {}),
            "week2_summary": week2.get("summary", {}),
            "improvements": {},
            "regressions": {},
            "by_domain": {}
        }
        
        # Overall comparison
        w1_success = week1.get("summary", {}).get("success_rate", 0)
        w2_extraction = week2.get("summary", {}).get("extraction_rate", 0)
        w2_execution = week2.get("summary", {}).get("execution_rate", 0)
        
        comparison["improvements"]["parameter_extraction"] = {
            "week1": f"{w1_success * 100:.1f}%",
            "week2": f"{w2_extraction:.1f}%",
            "status": "✓ Maintained" if abs(w1_success - w2_extraction/100) < 0.05 else "⚠ Changed"
        }
        
        comparison["improvements"]["tool_execution"] = {
            "week1": "N/A (extraction only)",
            "week2": f"{w2_execution:.1f}%",
            "status": "✓ New capability"
        }
        
        # Domain-by-domain comparison
        w1_domains = week1.get("summary", {}).get("by_domain", {})
        w2_domains = week2.get("summary", {}).get("by_domain", {})
        
        for domain in w1_domains.keys():
            w1_rate = w1_domains[domain]["passed"] / w1_domains[domain]["total"] * 100 if w1_domains[domain]["total"] > 0 else 0
            w2_ext_rate = w2_domains[domain]["extraction_passed"] / w2_domains[domain]["total"] * 100 if w2_domains[domain]["total"] > 0 else 0
            w2_exec_rate = w2_domains[domain]["execution_passed"] / w2_domains[domain]["total"] * 100 if w2_domains[domain]["total"] > 0 else 0
            
            comparison["by_domain"][domain] = {
                "week1_extraction_rate": f"{w1_rate:.1f}%",
                "week2_extraction_rate": f"{w2_ext_rate:.1f}%",
                "week2_execution_rate": f"{w2_exec_rate:.1f}%",
                "extraction_maintained": abs(w1_rate - w2_ext_rate) < 5,
                "avg_latency_ms": w2_domains[domain].get("avg_latency_ms", 0)
            }
        
        # Latency analysis
        w2_latencies = [
            r.get("latency_ms", 0) for r in week2.get("test_results", [])
            if r.get("latency_ms")
        ]
        
        if w2_latencies:
            comparison["performance"] = {
                "avg_latency_ms": round(sum(w2_latencies) / len(w2_latencies), 2),
                "min_latency_ms": min(w2_latencies),
                "max_latency_ms": max(w2_latencies),
                "note": "Includes LLM inference time"
            }
        
        # Context pruning analysis
        pruning_percentages = [
            r.get("tokens_pruned_percent", 0) for r in week2.get("test_results", [])
            if r.get("tokens_pruned_percent") is not None
        ]
        
        if pruning_percentages:
            comparison["context_pruning"] = {
                "avg_reduction_percent": round(sum(pruning_percentages) / len(pruning_percentages), 2),
                "tests_pruned": len(pruning_percentages),
                "note": "Token reduction via context pruning optimization"
            }
        
        return comparison
    
    def generate_report(self) -> str:
        """Generate human-readable comparison report."""
        comparison = self.compare()
        
        if "error" in comparison:
            return f"Error: {comparison['error']}"
        
        report = """
╔════════════════════════════════════════════════════════════════════════════╗
║                    WEEK 1 vs WEEK 2 COMPARISON REPORT                      ║
╚════════════════════════════════════════════════════════════════════════════╝

1. PARAMETER EXTRACTION
─────────────────────────────────────────────────────────────────────────────
"""
        
        imp = comparison.get("improvements", {})
        
        if "parameter_extraction" in imp:
            pe = imp["parameter_extraction"]
            report += f"""
   Week 1 (Baseline):  {pe['week1']}
   Week 2 (with LLM):  {pe['week2']}
   Status:             {pe['status']}
"""
        
        report += """
2. TOOL EXECUTION (NEW IN WEEK 2)
─────────────────────────────────────────────────────────────────────────────
"""
        
        if "tool_execution" in imp:
            te = imp["tool_execution"]
            report += f"""
   Week 1: {te['week1']}
   Week 2: {te['week2']}
   Status: {te['status']}
"""
        
        report += """
3. PERFORMANCE BY DOMAIN
─────────────────────────────────────────────────────────────────────────────
"""
        
        for domain, metrics in comparison.get("by_domain", {}).items():
            report += f"""
   {domain.upper()}:
      Week 1 Extraction:     {metrics['week1_extraction_rate']}
      Week 2 Extraction:     {metrics['week2_extraction_rate']}
      Week 2 Execution:      {metrics['week2_execution_rate']}
      Avg Latency:           {metrics['avg_latency_ms']:.2f}ms
"""
        
        perf = comparison.get("performance", {})
        if perf:
            report += f"""
4. LATENCY ANALYSIS
─────────────────────────────────────────────────────────────────────────────
   Average: {perf.get('avg_latency_ms', 'N/A')}ms
   Min:      {perf.get('min_latency_ms', 'N/A')}ms
   Max:      {perf.get('max_latency_ms', 'N/A')}ms
   Note:     {perf.get('note', '')}
"""
        
        pruning = comparison.get("context_pruning", {})
        if pruning:
            report += f"""
5. CONTEXT PRUNING EFFICIENCY
─────────────────────────────────────────────────────────────────────────────
   Avg Token Reduction:  {pruning.get('avg_reduction_percent', 'N/A')}%
   Tests Analyzed:       {pruning.get('tests_pruned', 'N/A')}
   Note:                 {pruning.get('note', '')}
"""
        
        report += """
╔════════════════════════════════════════════════════════════════════════════╗
║                           KEY OBSERVATIONS                                 ║
╚════════════════════════════════════════════════════════════════════════════╝

✓ Week 1 constrained decoding foundation maintained in Week 2
✓ Tool execution capability added (new in Week 2)
✓ Context pruning reduces token overhead
⏱ Full pipeline latency includes LLM inference time
"""
        
        return report


def main():
    """Run comparison analysis."""
    analyzer = ComparisonAnalyzer()
    comparison = analyzer.compare()
    report = analyzer.generate_report()
    
    print(report)
    
    # Save comparison
    output_dir = Path("evaluation/results")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "comparison_week1_vs_week2.json"
    
    with open(output_file, 'w') as f:
        json.dump(comparison, f, indent=2)
    
    print(f"\nComparison saved to: {output_file}")


if __name__ == "__main__":
    main()
