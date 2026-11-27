import json
import os
import time
from pathlib import Path

import pandas as pd
from huggingface_hub import InferenceClient



PROJECT_DIR = Path(
    "/store/subinay/Documents/scihigh2026"
)

INPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "SpringerSSAT-Val-SciHigh.csv"
)

OUTPUT_FILE = (
    PROJECT_DIR
    / "predictions"
    / "task2_qwen3_32b.jsonl"
)

MODEL = "Qwen/Qwen3-32B"

MAX_TOKENS = 256
TEMPERATURE = 0.7
TOP_P = 0.8
TOP_K = 20

SLEEP_AFTER_ERROR = 5

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True,
)



client = InferenceClient()



def build_prompt(abstract):

    return f"""Generate a concise, informative scientific paper title based on the abstract below.

Requirements:
- Return ONLY the proposed title.
- Do not use quotation marks.
- Do not explain your answer.
- Do not begin with "Title:".
- Preserve the main research topic, population/context, and important findings when appropriate.
- Prefer a natural academic title rather than a generic title.

Abstract:

{abstract}"""



def generate_title(abstract):

    response = client.chat.completions.create(

        model=MODEL,

        messages=[
            {
                "role": "user",
                "content": (
                    "/no_think\n"
                    + build_prompt(abstract)
                ),
            }
        ],

        max_tokens=MAX_TOKENS,

        temperature=TEMPERATURE,

        top_p=TOP_P,

        extra_body={
            "top_k": TOP_K,
        },
    )

    content = response.choices[0].message.content

    if content is None:
        raise RuntimeError(
            "Model returned no content."
        )

    title = content.strip()

   
    if (
        len(title) >= 2
        and title[0] == '"'
        and title[-1] == '"'
    ):
        title = title[1:-1].strip()

    return title


print("Loading dataset...")

df = pd.read_csv(
    INPUT_FILE,
    encoding="cp1252",
)

print(
    f"Loaded {len(df)} examples."
)


completed = {}

if OUTPUT_FILE.exists():

    print(
        f"Existing output found: {OUTPUT_FILE}"
    )

    with open(
        OUTPUT_FILE,
        "r",
        encoding="utf-8",
    ) as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            try:

                item = json.loads(line)

                completed[item["index"]] = item

            except Exception:
                continue

    print(
        f"Already completed: "
        f"{len(completed)}"
    )


start_time = time.time()

successes = 0
failures = 0

total = len(df)


for idx, row in df.iterrows():

    if idx in completed:

        continue

    abstract = str(
        row["Abstract"]
    )

    reference = str(
        row["Title"]
    )

    print(
        f"\n[{idx + 1}/{total}] "
        f"Generating title..."
    )

    while True:

        try:

            prediction = generate_title(
                abstract
            )

            result = {
                "index": int(idx),
                "abstract": abstract,
                "prediction": prediction,
                "reference": reference,
                "model": MODEL,
                "status": "success",
            }

            with open(
                OUTPUT_FILE,
                "a",
                encoding="utf-8",
            ) as f:

                f.write(
                    json.dumps(
                        result,
                        ensure_ascii=False,
                    )
                    + "\n"
                )

            completed[idx] = result

            successes += 1

            elapsed = (
                time.time()
                - start_time
            )

            rate = (
                successes / elapsed
                if elapsed > 0
                else 0
            )

            remaining = (
                total
                - len(completed)
            )

            eta = (
                remaining / rate
                if rate > 0
                else 0
            )

            print(
                f"Prediction: {prediction}"
            )

            print(
                f"Progress: "
                f"{len(completed)}/{total} "
                f"| "
                f"{rate:.2f} examples/sec "
                f"| "
                f"ETA: {eta / 60:.1f} min"
            )

            break

        except Exception as e:

            failures += 1

            print(
                f"ERROR: {type(e).__name__}: {e}"
            )

            print(
                f"Retrying in "
                f"{SLEEP_AFTER_ERROR}s..."
            )

            time.sleep(
                SLEEP_AFTER_ERROR
            )


print("\n" + "=" * 60)

print("TASK 2 COMPLETE")

print(
    f"Examples: {total}"
)

print(
    f"Successful: {len(completed)}"
)

print(
    f"Errors/retries: {failures}"
)

print(
    f"Output: {OUTPUT_FILE}"
)

print("=" * 60)
