"""Run each recorded experiment from the repository root; every step must succeed."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
steps = [
    "evaluate_attempts", "run_course_baseline", "compare_impact_gate",
    "compare_first_cross", "run_course_stride3", "compare_stride3_gate",
    "run_course_short10", "compare_short10_gate", "replay_continuous_pair"
]
for step in steps:
    subprocess.run([sys.executable, str(root / "src" / (step + ".py"))], cwd=root, check=True)
