from pathlib import Path
import subprocess
import sys
import time

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
SYSTEM = ROOT / "src/system"

start = time.time()

def run_script(script, arguments=None):

    command = [
        sys.executable,
        str(SCRIPTS / script)
    ]

    if arguments:
        command.extend(arguments)

    print("\n" + "=" * 75, flush=True)
    print(f"RUNNING: {script}", flush=True)
    print("=" * 75, flush=True)

    subprocess.run(
        command,
        cwd=SYSTEM,
        check=True
    )

try:

    # Stage 1: Train and evaluate OctoWatch
    run_script(
        "run_experiments.py",
        sys.argv[1:]
    )

    # Stage 2: Aggregate completed results
    run_script("aggregate_results.py")

    # Stage 3: Generate plots
    run_script("generate_result_plots.py")

except subprocess.CalledProcessError as error:

    print("\nPIPELINE STOPPED DUE TO AN ERROR")
    print(error)
    print("Completed experiments remain saved.")
    sys.exit(1)

elapsed = time.time() - start

print("\n" + "=" * 75)
print("PIPELINE COMPLETED SUCCESSFULLY")
print(f"Total time: {elapsed / 60:.2f} minutes")
print(f"Total time: {elapsed / 3600:.2f} hours")
print("=" * 75)

