import os
from pathlib import Path

def write_report(phase: int, results: list[dict]):
    report_dir = Path("docs/verification")
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"phase-{phase}.md"
    
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# Phase {phase} Verification Report\n\n")
        f.write("| ID | Method | Command | Result | Evidence | Defects Found & Fixed |\n")
        f.write("|---|---|---|---|---|---|\n")
        
        for r in results:
            ev = r['evidence'].replace('\n', '<br>')
            if len(ev) > 200:
                ev = ev[:197] + "..."
            
            f.write(f"| {r['id']} | {r['method']} | `{r['command']}` | **{r['result']}** | {ev} | {r['defects']} |\n")
