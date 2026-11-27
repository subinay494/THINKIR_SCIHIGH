import json
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path("/store/subinay/Documents/scihigh2026")
DATA_DIR = PROJECT_DIR / "data"


def write_jsonl(records, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

springer_train = pd.read_csv(
    DATA_DIR / "SpringerSSAT-Train-SciHigh.csv",
    encoding="latin-1",
)

springer_val = pd.read_csv(
    DATA_DIR / "SpringerSSAT-Val-SciHigh.csv",
    encoding="latin-1",
)


def make_springer_example(row):
    return {
        "messages": [
            {
                "role": "user",
                "content": (
                    "Generate a concise scientific title for the following "
                    "research abstract.\n\n"
                    f"Abstract:\n{row['Abstract']}"
                ),
            },
            {
                "role": "assistant",
                "content": str(row["Title"]),
            },
        ]
    }


write_jsonl(
    [make_springer_example(row) for _, row in springer_train.iterrows()],
    DATA_DIR / "springer_train.jsonl",
)

write_jsonl(
    [make_springer_example(row) for _, row in springer_val.iterrows()],
    DATA_DIR / "springer_val.jsonl",
)

mixsub_train = pd.read_csv(
    DATA_DIR / "MixSub-SciHigh_train_FIRE.csv",
)

mixsub_val = pd.read_csv(
    DATA_DIR / "MixSub-SciHigh_val_FIRE.csv",
)


def make_mixsub_example(row):
    return {
        "messages": [
            {
                "role": "user",
                "content": (
                    "Generate concise scientific highlights for the "
                    "following research abstract.\n\n"
                    f"Abstract:\n{row['Abstract']}"
                ),
            },
            {
                "role": "assistant",
                "content": str(row["Highlights"]),
            },
        ]
    }


write_jsonl(
    [make_mixsub_example(row) for _, row in mixsub_train.iterrows()],
    DATA_DIR / "mixsub_train.jsonl",
)

write_jsonl(
    [make_mixsub_example(row) for _, row in mixsub_val.iterrows()],
    DATA_DIR / "mixsub_val.jsonl",
)


print("Dataset preparation complete.")

for path in [
    DATA_DIR / "springer_train.jsonl",
    DATA_DIR / "springer_val.jsonl",
    DATA_DIR / "mixsub_train.jsonl",
    DATA_DIR / "mixsub_val.jsonl",
]:
    with open(path, "r", encoding="utf-8") as f:
        count = sum(1 for _ in f)

    print(f"{path.name}: {count:,} examples")
