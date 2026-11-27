import json
import time
from pathlib import Path

import pandas as pd
from huggingface_hub import InferenceClient


MODEL = "moonshotai/Kimi-K3"

TRAIN_PATH = "data/SpringerSSAT-Train-SciHigh.csv"
TEST_PATH = "data/SpringerSSAT-Test-SciHigh(Masked).csv"

OUTPUT_PATH = Path("predictions/task2_kimi_k3_fewshot.jsonl")

FEWSHOT_INDICES = [0, 2, 3, 4, 5]

MAX_TOKENS = 512
TEMPERATURE = 0.3
TOP_P = 0.95
TOP_K = 20

MAX_RETRIES = 5
RETRY_BASE_SECONDS = 5



print("=" * 70)
print("TASK 2 — KIMI-K3 FEW-SHOT TITLE GENERATION")
print("=" * 70)

train = pd.read_csv(
    TRAIN_PATH,
    encoding="cp1252",
)

test = pd.read_csv(
    TEST_PATH,
    encoding="cp1252",
)

print(f"Training rows: {len(train)}")
print(f"Test rows:     {len(test)}")
print(f"Few-shot IDs:  {FEWSHOT_INDICES}")

assert "Abstract" in train.columns
assert "Title" in train.columns
assert "Abstract" in test.columns

assert all(
    0 <= i < len(train)
    for i in FEWSHOT_INDICES
)


def build_prompt(abstract):
    prompt = """You are generating concise scientific titles from research abstracts.

Study the examples below to learn the title style. Titles should accurately capture
the central subject, relationship, finding, population, location, or contribution
when relevant. Follow the style of the examples, but do not copy their wording or
force a particular title structure.

Return ONLY one title. Do not provide explanations, reasoning, quotation marks,
or multiple alternatives.

"""

    for n, idx in enumerate(FEWSHOT_INDICES, 1):
        prompt += f"""Example {n}

Abstract:
{train.iloc[idx]["Abstract"]}

Reference title:
{train.iloc[idx]["Title"]}

"""

    prompt += f"""Now generate a title for this abstract.

Abstract:
{abstract}

Return ONLY the title.
"""

    return prompt


def clean_title(text):
    if text is None:
        return ""

    text = str(text).strip()

   
    if len(text) >= 2:
        if (
            (text.startswith('"') and text.endswith('"'))
            or
            (text.startswith("'") and text.endswith("'"))
        ):
            text = text[1:-1].strip()


    prefixes = [
        "Title:",
        "title:",
        "TITLE:",
    ]

    for prefix in prefixes:
        if text.startswith(prefix):
            text = text[len(prefix):].strip()

    return text


OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

existing = {}

if OUTPUT_PATH.exists():
    print(f"\nExisting checkpoint found: {OUTPUT_PATH}")

    with OUTPUT_PATH.open(
        "r",
        encoding="utf-8",
    ) as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            try:
                row = json.loads(line)

                idx = row.get("index")

                if idx is not None:
                    existing[int(idx)] = row

            except json.JSONDecodeError:
                print("Warning: ignoring malformed checkpoint line.")

    print(f"Checkpointed examples: {len(existing)}")



client = InferenceClient()

print("\nStarting generation...")
print(f"Output: {OUTPUT_PATH}")
print()



successful = 0
errors = 0
skipped = 0

start_time = time.time()

for i in range(len(test)):


    if i in existing and existing[i].get("prediction"):
        skipped += 1
        continue

    abstract = str(test.iloc[i]["Abstract"])

    prompt = build_prompt(abstract)

    prediction = ""
    last_error = None


    for attempt in range(1, MAX_RETRIES + 1):

        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                extra_body={
                    "top_k": TOP_K,
                },
            )

            message = response.choices[0].message

            prediction = clean_title(
                message.content
            )

            if not prediction:
                raise RuntimeError(
                    "Model returned empty content."
                )

            break

        except Exception as e:
            last_error = repr(e)

            print(
                f"\n[{i + 1}/{len(test)}] "
                f"Attempt {attempt}/{MAX_RETRIES} failed:"
            )
            print(last_error)

            if attempt < MAX_RETRIES:
                sleep_seconds = RETRY_BASE_SECONDS * attempt

                print(
                    f"Retrying in {sleep_seconds}s..."
                )

                time.sleep(sleep_seconds)


    if prediction:

        row = {
            "index": i,
            "prediction": prediction,
            "reference": None,
            "model": MODEL,
            "fewshot_indices": FEWSHOT_INDICES,
        }

        with OUTPUT_PATH.open(
            "a",
            encoding="utf-8",
        ) as f:
            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )

        successful += 1

        elapsed = time.time() - start_time

        completed = successful + skipped

        rate = (
            completed / elapsed
            if elapsed > 0
            else 0
        )

        remaining = len(test) - completed

        eta = (
            remaining / rate
            if rate > 0
            else 0
        )

        print(
            f"[{i + 1}/{len(test)}] "
            f"Generating title..."
        )

        print(
            f"Prediction: {prediction}"
        )

        print(
            f"Progress: {completed}/{len(test)} "
            f"| {rate:.2f} examples/sec "
            f"| ETA: {eta / 60:.1f} min"
        )

    else:

        errors += 1

        row = {
            "index": i,
            "prediction": "",
            "reference": None,
            "model": MODEL,
            "fewshot_indices": FEWSHOT_INDICES,
            "error": last_error,
        }

        with OUTPUT_PATH.open(
            "a",
            encoding="utf-8",
        ) as f:
            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )

        print(
            f"[{i + 1}/{len(test)}] "
            f"FAILED after {MAX_RETRIES} attempts."
        )


print()
print("=" * 70)
print("TASK 2 KIMI-K3 COMPLETE")
print("=" * 70)
print(f"Test examples:       {len(test)}")
print(f"New successful:       {successful}")
print(f"Previously completed: {skipped}")
print(f"Errors:               {errors}")
print(f"Output:               {OUTPUT_PATH}")
print("=" * 70)
