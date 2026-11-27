import json
import os
import time
from pathlib import Path

from huggingface_hub import InferenceClient



RETRIEVAL_FILE = Path(
    "predictions/task1_run2_similarity_retrieval.jsonl"
)

OUTPUT_FILE = Path(
    "predictions/task1_run2_kimi_k3_similarity_fewshot.jsonl"
)

MODEL = "moonshotai/Kimi-K3"

TOP_K = 3

MAX_TOKENS = 800
TEMPERATURE = 0.2
TOP_P = 0.95

MAX_RETRIES = 5

RETRY_DELAYS = [5, 10, 20, 30, 60]



token = os.environ.get("HF_TOKEN", "")

if not token:
    raise RuntimeError(
        "HF_TOKEN is not set. Export the Hugging Face key first."
    )


rows = []

with open(RETRIEVAL_FILE, encoding="utf-8") as f:
    for line in f:
        line = line.strip()

        if line:
            rows.append(json.loads(line))


print("=" * 70)
print("TASK 1 RUN 2 — KIMI K3 SIMILARITY FEW-SHOT")
print("=" * 70)

print("Retrieval rows:", len(rows))
print("Model:", MODEL)
print("Top-K:", TOP_K)
print()


completed = {}

if OUTPUT_FILE.exists():

    print("Existing output found:")
    print(OUTPUT_FILE)

    with open(OUTPUT_FILE, encoding="utf-8") as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            try:
                r = json.loads(line)

                idx = r.get("test_index")

                prediction = r.get("prediction")

                if (
                    idx is not None
                    and prediction
                    and str(prediction).strip()
                ):
                    completed[int(idx)] = r

            except Exception:
                continue

    print("Previously completed:", len(completed))
    print()


client = InferenceClient(
    token=token
)


COMMON_INSTRUCTIONS = """You are generating research highlights from scientific abstracts.

Generate concise, factual scientific highlights based ONLY on the CURRENT TEST ABSTRACT.

The highlights should:
- identify the main purpose or research question;
- report important methods or study context when useful;
- state the principal findings/results when reported;
- preserve important populations, locations, variables, or conditions;
- remain concise and factual;
- avoid unsupported information;
- never invent results, methods, populations, or conclusions.

The retrieved training examples are provided as individualized few-shot guidance.

The Rank 1 example is the closest semantic match and should receive the
greatest influence for style, organization, level of detail, and scientific
highlight structure.

Ranks 2 and 3 provide secondary guidance.

IMPORTANT:
The retrieved examples are NOT evidence about the current study.
Do not transfer facts, results, populations, methods, or conclusions from
the examples into the current test abstract.

Use only facts supported by the CURRENT TEST ABSTRACT.

Return ONLY the highlights.
Do not provide explanations, reasoning, headings, quotation marks, or alternatives.
"""


def build_prompt(row):

    prompt = COMMON_INSTRUCTIONS

    prompt += """

INDIVIDUALIZED FEW-SHOT EXAMPLES

"""

    for example in row["neighbors"][:TOP_K]:

        rank = example["rank"]

        if rank == 1:
            strength = "PRIMARY / CLOSEST MATCH"
        else:
            strength = "SECONDARY MATCH"

        prompt += f"""

Retrieved Example {rank} — {strength}

Training abstract:
{example["abstract"]}

Reference highlights:
{example["highlights"]}
"""

    prompt += """

CURRENT TEST ABSTRACT


"""

    prompt += row["test_abstract"]

    prompt += """

OUTPUT


Return ONLY the highlights for the CURRENT TEST ABSTRACT.
"""

    return prompt


def generate(row):

    prompt = build_prompt(row)

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            response = client.chat_completion(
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
            )

            content = response.choices[0].message.content

            if content is None:
                raise RuntimeError("Model returned empty content.")

            content = str(content).strip()

            if not content:
                raise RuntimeError("Model returned blank prediction.")

            return content, response.choices[0].finish_reason

        except Exception as e:

            last_error = e

            print(
                f"  Attempt {attempt}/{MAX_RETRIES} failed: "
                f"{type(e).__name__}: {e}"
            )

            if attempt < MAX_RETRIES:

                delay = RETRY_DELAYS[
                    min(attempt - 1, len(RETRY_DELAYS) - 1)
                ]

                print(f"  Retrying in {delay}s...")
                time.sleep(delay)

    raise last_error


OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

total = len(rows)

for counter, row in enumerate(rows, 1):

    test_index = int(row["test_index"])
    filename = row["test_filename"]


    if test_index in completed:

        print(
            f"[{counter}/{total}] SKIP | "
            f"Filename={filename}"
        )

        continue

 

    print(
        f"[{counter}/{total}] "
        f"Generating | Filename={filename}"
    )

    try:

        prediction, finish_reason = generate(row)

        result = {
            "test_index": test_index,
            "test_filename": filename,
            "prediction": prediction,
            "finish_reason": finish_reason,
        }

      
        with open(
            OUTPUT_FILE,
            "a",
            encoding="utf-8"
        ) as f:

            f.write(
                json.dumps(
                    result,
                    ensure_ascii=False
                )
                + "\n"
            )

        completed[test_index] = result

        print(
            f"[{counter}/{total}] OK | "
            f"Filename={filename} | "
            f"Finish={finish_reason}"
        )

    except Exception as e:

        print()
        print(
            f"[{counter}/{total}] FAILED | "
            f"Filename={filename}"
        )

        print(
            f"  Final error: "
            f"{type(e).__name__}: {e}"
        )

        print(
            "  Continuing to next abstract..."
        )

        print()

        continue

print()
print("=" * 70)
print("TASK 1 RUN 2 COMPLETE")
print("=" * 70)

print("Total test abstracts:", total)
print("Successful:", len(completed))
print("Missing:", total - len(completed))
print("Output:", OUTPUT_FILE)

print("=" * 70)
