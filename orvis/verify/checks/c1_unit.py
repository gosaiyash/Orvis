import sys
import subprocess

def run() -> tuple[bool, str]:
    # Run pytest for the unit tests
    result = subprocess.run([sys.executable, "-m", "pytest", "tests/unit/"], capture_output=True, text=True)
    if result.returncode == 0:
        return True, "All unit tests passed."
    return False, f"Unit tests failed:\n{result.stdout}\n{result.stderr}"
