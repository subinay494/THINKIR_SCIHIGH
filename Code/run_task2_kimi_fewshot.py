import csv
import json
import os
import time
from pathlib import Path

from huggingface_hub import InferenceClient


MODEL = "moonshotai/Kimi-K3"

TEST_FILE = Path("data/SpringerSSAT-Test-SciHigh(Masked).csv")
TRAIN_FILE = Path("data/SpringerSSAT-Train-SciHigh.csv")
OUTPUT_FILE = Path("predictions/task2_kimi_k3_fewshot.jsonl")

MAX_TOKENS = 512
TEMPERATURE = 0.3
TOP_P = 0.8
TOP_K = 20

FEWSHOT_INDICES = [0, 2, 3, 4, 5]


def load_csv(path):
    with path.open("r", encoding="cp1252", newline="") as f:
        return list(csv.DictReader(f))


def build_prompt(train_rows, abstract):
    parts = [
        """You are generating concise scientific titles from research abstracts.

Study the examples below to learn the title style. Titles should accurately capture
the central subject, relationship, finding, population, location, or contribution
when relevant. Follow the style of the examples, but do not copy their wording or
force a particular title structure.

Return ONLY one title. Do not provide explanations, reasoning, quotation marks,
or multiple alternatives.

"""
    ]

    for n, idx in enumerate(FEWSHOT_INDICES, 1):
        row = train_rows[idx]

        parts.append(
            f"""Example {n}

Abstract:
{row["Abstract"]}

Reference title:
{row["Title"]}

"""
        )

    parts.append(
        f"""Now generate a title for this abstract.

Abstract:
{abstract}

Title:"""
    )

    return "\n".join(parts)


def generate_title(client, prompt):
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

    content = message.content

    if not content:
        raise RuntimeError(
            f"Empty content. reasoning={repr(message.reasoning_content)[:500]}"
        )

    title = content.strip()

    if len(title) >= 2 and (
        (title[0] == '"' and title[-1] == '"')
        or (title[0] == "'" and title[-1] == "'")
    ):
        title = title[1:-1].strip()

    if "\n" in title:
        title = title.splitlines()[0].strip()

    return title


def load_existing(path):
    completed = {}

    if not path.exists():
        return completed

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            row = json.loads(line)

            if row.get("prediction"):
                completed[row["index"]] = row

    return completed


def main():
    token = os.environ.get("MOONSHOT_API_KEY")

    if not token:
        raise RuntimeError(
            "MOONSHOT_API_KEY is not set."
        )

    test_rows = load_csv(TEST_FILE)
    train_rows = load_csv(TRAIN_FILE)

    print("=" * 70)
    print("TASK 2 — KIMI K3 FEW-SHOT")
    print("=" * 70)
    print(f"Model:       {MODEL}")
    print(f"Test rows:   {len(test_rows)}")
    print(f"Train rows:  {len(train_rows)}")
    print(f"Few-shot:    {FEWSHOT_INDICES}")
    print(f"Output:      {OUTPUT_FILE}")
    print()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    completed = load_existing(OUTPUT_FILE)

    print(f"Already completed: {len(completed)}")
    print()

    client = InferenceClient(
        api_key=token,
    )

    with OUTPUT_FILE.open(
        "a",
        encoding="utf-8",
    ) as out:

        for i, row in enumerate(test_rows):

            if i in completed:
                print(
                    f"[{i + 1}/{len(test_rows)}] SKIP — already done"
                )
                continue

            abstract = row["Abstract"]

            print(
                f"[{i + 1}/{len(test_rows)}] Generating title..."
            )

            prompt = build_prompt(
                train_rows,
                abstract,
            )

            prediction = None
            last_error = None

            for attempt in range(1, 6):

                try:
                    prediction = generate_title(
                        client,
                        prompt,
                    )
                    break

                except Exception as e:
                    last_error = e

                    print(
                        f"  Attempt {attempt}/5 failed: "
                        f"{type(e).__name__}: {e}"
                    )

                  
                    if attempt < 5:
                        time.sleep(
                            min(5 * attempt, 30)
                        )

            if prediction is None:
                print(
                    "  ERROR after 5 attempts."
                )

                
                result = {
                    "index": i,
                    "abstract": abstract,
                    "prediction": None,
                    "error": str(last_error),
                }

                out.write(
                    json.dumps(
                        result,
                        ensure_ascii=False,
                    )
                    + "\n"
                )

                out.flush()

                continue

            result = {
                "index": i,
                "abstract": abstract,
                "prediction": prediction,
            }

            out.write(
                json.dumps(
                    result,
                    ensure_ascii=False,
                )
                + "\n"
            )

            out.flush()

            print(
                f"Prediction: {prediction}"
            )

    print()
    print("=" * 70)
    print("TASK 2 KIMI FEW-SHOT COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
