import json
import re
from pathlib import Path
from statistics import mean, median

from nltk.translate.bleu_score import corpus_bleu
from rouge_score import rouge_scorer


INPUT = Path("predictions/task2_qwen3_32b.jsonl")
OUTPUT = Path("predictions/task2_qwen3_32b_metrics.json")


def normalize(text):
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def tokenize(text):
    return re.findall(r"\w+|[^\w\s]", normalize(text))


with INPUT.open(encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]

predictions = [r["prediction"].strip() for r in rows]
references = [r["reference"].strip() for r in rows]

exact_matches = sum(
    normalize(p) == normalize(r)
    for p, r in zip(predictions, references)
)

exact_match = exact_matches / len(rows)

references_tok = [[tokenize(r)] for r in references]
predictions_tok = [tokenize(p) for p in predictions]

bleu1 = corpus_bleu(
    references_tok,
    predictions_tok,
    weights=(1, 0, 0, 0),
)

bleu2 = corpus_bleu(
    references_tok,
    predictions_tok,
    weights=(0.5, 0.5, 0, 0),
)

bleu3 = corpus_bleu(
    references_tok,
    predictions_tok,
    weights=(1/3, 1/3, 1/3, 0),
)

bleu4 = corpus_bleu(
    references_tok,
    predictions_tok,
    weights=(0.25, 0.25, 0.25, 0.25),
)

scorer = rouge_scorer.RougeScorer(
    ["rouge1", "rouge2", "rougeL"],
    use_stemmer=True,
)

rouge_scores = {
    "rouge1": [],
    "rouge2": [],
    "rougeL": [],
}

for prediction, reference in zip(predictions, references):
    scores = scorer.score(reference, prediction)

    for metric in rouge_scores:
        rouge_scores[metric].append(scores[metric])


def average_rouge(metric):
    scores = rouge_scores[metric]

    return {
        "precision": mean(x.precision for x in scores),
        "recall": mean(x.recall for x in scores),
        "f1": mean(x.fmeasure for x in scores),
    }


rouge_results = {
    metric: average_rouge(metric)
    for metric in rouge_scores
}

pred_lengths = [
    len(tokenize(p))
    for p in predictions
]

ref_lengths = [
    len(tokenize(r))
    for r in references
]

length_ratios = [
    len(tokenize(p)) / max(len(tokenize(r)), 1)
    for p, r in zip(predictions, references)
]

results = {
    "model": "Qwen/Qwen3-32B",
    "task": "Scientific title generation",
    "dataset": "SpringerSSAT-Val-SciHigh",
    "examples": len(rows),

    "exact_match": exact_match,

    "bleu": {
        "bleu1": bleu1,
        "bleu2": bleu2,
        "bleu3": bleu3,
        "bleu4": bleu4,
    },

    "rouge": rouge_results,

    "length": {
        "prediction_mean_tokens": mean(pred_lengths),
        "prediction_median_tokens": median(pred_lengths),
        "reference_mean_tokens": mean(ref_lengths),
        "reference_median_tokens": median(ref_lengths),
        "mean_length_ratio": mean(length_ratios),
    },
}


with OUTPUT.open("w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print()
print("=" * 70)
print("TASK 2 EVALUATION")
print("=" * 70)

print(f"Model:             {results['model']}")
print(f"Examples:          {results['examples']}")
print()

print("EXACT MATCH")
print(f"  Exact Match:     {exact_match:.4f}")
print()

print("BLEU")
print(f"  BLEU-1:          {bleu1:.4f}")
print(f"  BLEU-2:          {bleu2:.4f}")
print(f"  BLEU-3:          {bleu3:.4f}")
print(f"  BLEU-4:          {bleu4:.4f}")
print()

print("ROUGE")

for metric, values in rouge_results.items():
    print(
        f"  {metric.upper():7s} "
        f"P={values['precision']:.4f} "
        f"R={values['recall']:.4f} "
        f"F1={values['f1']:.4f}"
    )

print()

print("LENGTH")

print(
    f"  Prediction mean:   "
    f"{results['length']['prediction_mean_tokens']:.2f} tokens"
)

print(
    f"  Reference mean:    "
    f"{results['length']['reference_mean_tokens']:.2f} tokens"
)

print(
    f"  Mean length ratio: "
    f"{results['length']['mean_length_ratio']:.3f}"
)

print()
print("=" * 70)
print(f"Metrics saved to: {OUTPUT}")
print("=" * 70)
