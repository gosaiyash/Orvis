import argparse
import sys
import subprocess
from orvis.verify import report

def run_check(check_module: str) -> tuple[bool, str]:
    import importlib
    try:
        mod = importlib.import_module(f"orvis.verify.checks.{check_module}")
        return mod.run()
    except Exception as e:
        return False, f"Check failed to execute: {e}"

def main():
    parser = argparse.ArgumentParser(description="Orvis 10-Check Gate Runner")
    parser.add_argument("--phase", type=int, required=True, help="Phase number to verify")
    args = parser.parse_args()
    
    print(f"Starting 10-Check Verification for Phase {args.phase}")
    print("=" * 50)
    
    checks = [
        ("C1", "c1_unit", "Unit tests"),
        ("C2", "c2_integration", "Integration tests"),
        ("C3", "c3_e2e", "End-to-end scenario scripts"),
        ("C4", "c4_property", "Property-based tests"),
        ("C5", "c5_golden", "Golden-set evaluation"),
        ("C6", "c6_adversarial", "Negative & adversarial tests"),
        ("C7", "c7_fault", "Fault injection & recovery"),
        ("C8", "c8_benchmark", "Performance & resource benchmark"),
        ("C9", "c9_static", "Static analysis & hygiene"),
        ("C10", "c10_review", "Independent cross-check"),
    ]
    
    results = []
    all_passed = True
    
    for check_id, module_name, desc in checks:
        print(f"Running {check_id}: {desc}...")
        passed, evidence = run_check(module_name)
        results.append({
            "id": check_id,
            "method": desc,
            "command": f"python -m orvis.verify.checks.{module_name}",
            "result": "PASS" if passed else "FAIL",
            "evidence": evidence,
            "defects": "None found" if passed else "Pending manual resolution"
        })
        if not passed:
            all_passed = False
            print(f"  -> FAIL. See report for details.")
        else:
            print(f"  -> PASS.")
            
    report.write_report(args.phase, results)
    
    if not all_passed:
        print(f"\n[FAIL] Phase {args.phase} verification failed. Check docs/verification/phase-{args.phase}.md")
        sys.exit(1)
        
    print(f"\n[PASS] Phase {args.phase} verification passed (10/10).")
    
if __name__ == "__main__":
    main()
