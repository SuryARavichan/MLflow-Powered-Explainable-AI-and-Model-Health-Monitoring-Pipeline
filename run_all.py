import subprocess
import sys

steps = [
    ("Train & Log model", ["python", "train_and_log.py"]),
    ("Compute SHAP", ["python", "explain_and_save.py"]),
    ("Evaluate", ["python", "evaluate.py"]),
    ("Monitor", ["python", "-c", "import monitor; monitor.monitor(\"data/test_sample.csv\",\"data/test_sample.csv\")"]),
    ("Generate Report", ["python", "report.py"])
]


def run_steps():
    for name, cmd in steps:
        print(f"=== {name} ===")
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"Step '{name}' failed (exit {r.returncode}). Stopping.")
            sys.exit(r.returncode)

if __name__ == "__main__":
    run_steps()

    
