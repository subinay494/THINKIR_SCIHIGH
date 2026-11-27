import os
import json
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

TOTAL_EXPECTED = 1840


HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()

if not HF_TOKEN:
    raise RuntimeError(
        "HF_TOKEN is not set. Export your current Hugging Face token first."
    )

print("=" * 70)
print("TASK 1 RUN 2 — KIMI K3 SIMILARITY FEW-SHOT")
print("=" * 70)
print("HF_TOKEN present:", True)
print("HF_TOKEN length:", len(HF_TOKEN))
print("Model:", MODEL)



retrieval_rows = []

with open(RETRIEVAL_FILE, encoding="utf-8") as f:
    for line in f:
        if line.strip():
            retrieval_rows.append(json.loads(line))

if len(retrieval_rows) != TOTAL_EXPECTED:
    raise RuntimeError(
        f"Expected {TOTAL_EXPECTED} retrieval rows, "
        f"found {len(retrieval_rows)}"
    )

print()
print("Retrieval rows:", len(retrieval_rows))



existing = {}

if OUTPUT_FILE.exists():

    with open(OUTPUT_FILE, encoding="utf-8") as f:

        for line in f:

            if not line.strip():
                continue

            try:
                r = json.loads(line)
            except Exception:
                continue

            idx = r.get("test_index")

            if idx is not None:
                existing[idx] = r



successful = {}

for idx, r in existing.items():

    prediction = (r.get("prediction") or "").strip()
    finish_reason = r.get("finish_reason")

    if prediction and finish_reason == "stop":
        successful[idx] = r



todo = [
    idx
    for idx in range(TOTAL_EXPECTED)
    if idx not in successful
]


print()
print("=" * 70)
print("RESUME STATUS")
print("=" * 70)
print("Total expected:", TOTAL_EXPECTED)
print("Already successful:", len(successful))
print("Remaining:", len(todo))
print("=" * 70)



backup_file = OUTPUT_FILE.with_suffix(
    OUTPUT_FILE.suffix + ".before_resume"
)

if OUTPUT_FILE.exists() and not backup_file.exists():

    with open(OUTPUT_FILE, "rb") as src:
        with open(backup_file, "wb") as dst:
            dst.write(src.read())

    print("Backup created:", backup_file)



with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as f:

    for idx in sorted(successful):

        f.write(
            json.dumps(
                successful[idx],
                ensure_ascii=False
            )
            + "\n"
        )


client = InferenceClient(
    api_key=HF_TOKEN
)


COMMON_INSTRUCTION = """
You are generating concise research highlights from a scientific abstract.

Use the similar training examples only to learn the style, organization,
and level of detail.

The TARGET ABSTRACT is the only source of facts.

Write 3–5 concise scientific highlight sentences.

Each highlight should:
- state an important purpose, method, finding, or conclusion;
- be factual and directly supported by the target abstract;
- preserve important populations, variables, conditions, or locations;
- avoid unnecessary background;
- avoid repetition.

Do NOT copy facts or results from the reference examples unless those
facts are explicitly supported by the TARGET ABSTRACT.

Return ONLY the final highlights.
Do NOT provide reasoning.
Do NOT provide analysis.
Do NOT explain your answer.
Do NOT add a heading.
Keep the response concise.
"""


def build_prompt(row):

    target_abstract = row["test_abstract"]

    neighbors = row.get("neighbors", [])

    prompt = COMMON_INSTRUCTION

    prompt += """

Below are similar training examples. Learn their scientific
highlight style and level of compression.

"""

    for neighbor in neighbors[:3]:

        prompt += f"""

REFERENCE EXAMPLE {neighbor.get("rank", "")}

Training abstract:
{neighbor.get("abstract", "")}

Reference highlights:
{neighbor.get("highlights", "")}

"""

    prompt += """

TARGET ABSTRACT


"""

    prompt += target_abstract

    prompt += """


FINAL HIGHLIGHTS

"""

    return prompt


def append_result(record):

    with open(
        OUTPUT_FILE,
        "a",
        encoding="utf-8"
    ) as f:

        f.write(
            json.dumps(
                record,
                ensure_ascii=False
            )
            + "\n"
        )


success_count = len(successful)
failed_count = 0


for position, idx in enumerate(todo, 1):

    row = retrieval_rows[idx]

    filename = row.get("test_filename")

    print()
    print(
        f"[{position}/{len(todo)}] "
        f"TEST INDEX={idx} | FILENAME={filename}"
    )

    prompt = build_prompt(row)

    try:

        response = client.chat.completions.create(

            model=MODEL,

            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            
            max_tokens=400,

         
            temperature=0.2,
        )

        choice = response.choices[0]

        prediction = (
            choice.message.content or ""
        ).strip()

        finish_reason = choice.finish_reason

        if prediction and finish_reason == "stop":

            record = {
                "test_index": idx,
                "test_filename": filename,
                "prediction": prediction,
                "finish_reason": "stop",
            }

            append_result(record)

            success_count += 1

            print(
                f"OK | Total successful: "
                f"{success_count}/{TOTAL_EXPECTED}"
            )


        else:

            failed_count += 1

            print(
                "INCOMPLETE | "
                f"finish_reason={finish_reason}"
            )

     


    except Exception as e:

        failed_count += 1

        print(
            "ERROR:",
            repr(e)
        )

     
        time.sleep(2)




final_rows = {}

if OUTPUT_FILE.exists():

    with open(
        OUTPUT_FILE,
        encoding="utf-8"
    ) as f:

        for line in f:

            if not line.strip():
                continue

            try:
                r = json.loads(line)
            except Exception:
                continue

            idx = r.get("test_index")

            if idx is not None:
                final_rows[idx] = r



complete_indices = set()

for idx, r in final_rows.items():

    prediction = (r.get("prediction") or "").strip()

    if prediction and r.get("finish_reason") == "stop":
        complete_indices.add(idx)


missing = [
    idx
    for idx in range(TOTAL_EXPECTED)
    if idx not in complete_indices
]



print()
print("=" * 70)
print("TASK 1 RUN 2 — FINAL STATUS")
print("=" * 70)

print("Expected:", TOTAL_EXPECTED)
print("Successful:", len(complete_indices))
print("Remaining:", len(missing))
print("Failed/incomplete this run:", failed_count)

if missing:

    print()
    print("First remaining indices:")
    print(missing[:30])

    print()
    print(
        "Run the same script again to retry the remaining "
        "indices."
    )

else:

    print()
    print("TASK 1 RUN 2 COMPLETE — 1840/1840")


print()
print("Output file:")
print(OUTPUT_FILE)

print("=" * 70)
