import subprocess
from pathlib import Path

RUNS = [
    "run1",
    "run2",
    "run3",
    "run4",
    "run5",
    "run6",
]

VAL_FILE = "data/mixsub_val.jsonl"

for run in RUNS:

    model_dir = f"checkpoints/hp_search/{run}"

    prediction_file = (
        f"evaluation/{run}_predictions.jsonl"
    )

    print("=" * 80)
    print(f"Evaluating {run}")
    print("=" * 80)

    subprocess.run(

        [

            "python",

            "scripts/evaluate_mixsub.py",

            "--model_dir",
            model_dir,

            "--val_file",
            VAL_FILE,

            "--output_file",
            prediction_file,

        ],

        check=True,

    )

    subprocess.run(

        [

            "python",

            "scripts/evaluate_metrics.py",

            "--prediction_file",
            prediction_file,

        ],

        check=True,

    )

print("\nFinished evaluating all runs.")
