import json
import os
import time
from pathlib import Path

import pandas as pd
from huggingface_hub import InferenceClient


PROJECT_DIR = Path(
    "/store/subinay/Documents/scihigh2026"
)

TRAIN_FILE = (
    PROJECT_DIR
    / "data"
    / "SpringerSSAT-Train-SciHigh.csv"
)

TEST_FILE = (
    PROJECT_DIR
    / "data"
    / "SpringerSSAT-Test-SciHigh(Masked).csv"
)

OUTPUT_FILE = (
    PROJECT_DIR
    / "predictions"
    / "task2_qwen3_32b_fewshot_test.jsonl"
)

MODEL = "Qwen/Qwen3-32B"

MAX_TOKENS = 256
TEMPERATURE = 0.3
TOP_P = 0.95
TOP_K = 20

TRAIN_INDICES = [0, 2, 3, 4, 5]

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True,
)


api_key = os.environ.get("MOONSHOT_API_KEY")

if not api_key:
    raise RuntimeError(
        "MOONSHOT_API_KEY is not set."
    )

client = InferenceClient(
    api_key=api_key
)


print("Loading datasets...")

train = pd.read_csv(
    TRAIN_FILE,
    encoding="cp1252",
)

test = pd.read_csv(
    TEST_FILE,
    encoding="cp1252",
)

print(f"Training examples: {len(train)}")
print(f"Test examples:     {len(test)}")


def build_prompt(abstract):

    prompt = """You are generating concise scientific paper titles from research abstracts.

Study the examples below to learn the style of the dataset.

Titles should:
- accurately represent the central research topic;
- preserve important population, location, relationship, method, or finding when relevant;
- sound like natural academic paper titles;
- be concise without removing important information;
- avoid generic wording;
- not copy wording from the examples unless it is scientifically necessary.

Do not invent findings that are not supported by the abstract.

Return ONLY ONE title.
Do not provide explanations, reasoning, alternatives, quotation marks, or a "Title:" prefix.

"""

    for n, idx in enumerate(TRAIN_INDICES, 1):

        example_abstract = str(
            train.iloc[idx]["Abstract"]
        )

        example_title = str(
            train.iloc[idx]["Title"]
        )

        prompt += f"""
Example {n}

Abstract:
{example_abstract}

Reference title:
{example_title}

"""

    prompt += f"""
Now generate a title for this abstract.

Abstract:
{abstract}

Return ONLY the title.
"""

    return prompt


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

   
    if title.lower().startswith("title:"):
        title = title[6:].strip()

    if not title:
        raise RuntimeError(
            "Model returned an empty title."
        )

    return title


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

            if not line.strip():
                continue

            try:
                item = json.loads(line)

                if (
                    "index" in item
                    and item.get("prediction")
                ):
                    completed[
                        int(item["index"])
                    ] = item

            except Exception:
                continue

    print(
        f"Already completed: {len(completed)}"
    )


total = len(test)

successes = 0
failures = 0

start_time = time.time()


for idx, row in test.iterrows():

    if idx in completed:
        continue

    abstract = str(
        row["Abstract"]
    )

    print(
        f"\n[{idx + 1}/{total}] Generating..."
    )

    attempts = 0

    while attempts < 5:

        attempts += 1

        try:

            prediction = generate_title(
                abstract
            )

            result = {
                "index": int(idx),
                "abstract": abstract,
                "prediction": prediction,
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

            print(
                f"TITLE: {prediction}"
            )

            print(
                f"Progress: "
                f"{len(completed)}/{total} "
                f"| Remaining: {remaining} "
                f"| Rate: {rate:.2f}/sec"
            )

            break

        except Exception as e:

            print(
                f"Attempt {attempts}/5 failed:"
            )
            print(
                repr(e)
            )

            if attempts < 5:
                time.sleep(5)

    else:

        failures += 1

        print(
            f"[{idx}] FAILED after 5 attempts."
        )


print()
print("=" * 70)
print("QWEN3-32B TEST GENERATION COMPLETE")
print("=" * 70)

print(
    f"Test examples:       {total}"
)

print(
    f"Successful total:    {len(completed)}"
)

print(
    f"New successful:      {successes}"
)

print(
    f"Failures this run:   {failures}"
)

print(
    f"Remaining:           "
    f"{total - len(completed)}"
)

print(
    f"Output:              {OUTPUT_FILE}"
)

print("=" * 70)
