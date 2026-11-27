import json
import os
from pathlib import Path

from huggingface_hub import InferenceClient


RETRIEVAL_FILE = Path(
    "predictions/task1_run2_similarity_retrieval.jsonl"
)

MODEL = "moonshotai/Kimi-K3"

TOP_K = 3


token = os.environ.get("HF_TOKEN", "")

if not token:
    raise RuntimeError(
        "HF_TOKEN is not set. Export the Hugging Face key first."
    )

rows = []

with open(RETRIEVAL_FILE, encoding="utf-8") as f:
    for line in f:
        if line.strip():
            rows.append(json.loads(line))


client = InferenceClient(
    token=token
)


COMMON_INSTRUCTIONS = """You are generating research highlights from scientific abstracts.

Write concise, factual scientific highlights based ONLY on the information
supported by the current abstract.

The highlights should:
- identify the main purpose or research question;
- report important methods or study context when useful;
- state the principal findings/results when reported;
- preserve important populations, locations, variables, or conditions;
- remain concise and factual;
- avoid unsupported information;
- do not invent results.

Study the retrieved examples for their concise scientific style and level of detail.
Use them as style and domain guidance, but do NOT copy their wording and do NOT
transfer facts from the examples into the current abstract.

Return ONLY the highlights.
Do not provide explanations, reasoning, headings, quotation marks, or alternatives.
"""


def build_prompt(row):

    prompt = COMMON_INSTRUCTIONS

    prompt += "\n\nSIMILAR TRAINING EXAMPLES:\n"

    for example in row["neighbors"][:TOP_K]:

        prompt += f"""

Example {example["rank"]}

Training abstract:
{example["abstract"]}

Reference highlights:
{example["highlights"]}
"""

    prompt += f"""


CURRENT TEST ABSTRACT

{row["test_abstract"]}

Return ONLY the highlights.
"""

    return prompt


print("=" * 70)
print("TASK 1 RUN 2 — KIMI K3 SIMILARITY FEW-SHOT SMOKE TEST")
print("=" * 70)

for row in rows[:5]:

    print()
    print("=" * 70)
    print(
        f"TEST INDEX: {row['test_index']} | "
        f"FILENAME: {row['test_filename']}"
    )
    print("=" * 70)

    prompt = build_prompt(row)

    try:

        response = client.chat_completion(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            max_tokens=500,
            temperature=0.2,
            top_p=0.95,
        )

        content = response.choices[0].message.content.strip()

        print()
        print("GENERATED HIGHLIGHTS:")
        print(content)

        print()
        print(
            "FINISH:",
            response.choices[0].finish_reason
        )

    except Exception as e:

        print()
        print("FAILED:")
        print(repr(e))


print()
print("=" * 70)
print("SMOKE TEST COMPLETE")
print("=" * 70)
