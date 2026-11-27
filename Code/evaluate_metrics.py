import argparse
import json
import statistics
import csv
from pathlib import Path

import sacrebleu
from rouge_score import rouge_scorer

from bert_score import score as bertscore
from nltk.translate.meteor_score import meteor_score

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prediction_file",
        required=True,
    )
    
    parser.add_argument(
    "--run_name",
    required=True,
    )

    args = parser.parse_args()

    references = []
    predictions = []

    with open(
        args.prediction_file,
        "r",
        encoding="utf-8",
    ) as f:

        for line in f:

            row = json.loads(line)

            reference = row["reference"].strip()
            prediction = row["prediction"].strip()

            references.append(reference)
            predictions.append(prediction)

    print(f"Examples: {len(predictions)}")

    scorer = rouge_scorer.RougeScorer(
        [
            "rouge1",
            "rouge2",
            "rougeL",
        ],
        use_stemmer=True,
    )

    rouge1_f1 = []
    rouge2_f1 = []
    rougeL_f1 = []

    for reference, prediction in zip(
        references,
        predictions,
    ):

        scores = scorer.score(
            reference,
            prediction,
        )

        rouge1_f1.append(
            scores["rouge1"].fmeasure
        )

        rouge2_f1.append(
            scores["rouge2"].fmeasure
        )

        rougeL_f1.append(
            scores["rougeL"].fmeasure
        )

    print()
    print("=" * 70)
    print("ROUGE F1")
    print("=" * 70)

    print(
        f"ROUGE-1: "
        f"{statistics.mean(rouge1_f1):.4f}"
    )

    print(
        f"ROUGE-2: "
        f"{statistics.mean(rouge2_f1):.4f}"
    )

    print(
        f"ROUGE-L: "
        f"{statistics.mean(rougeL_f1):.4f}"
    )


    bleu = sacrebleu.corpus_bleu(
        predictions,
        [references],
    )

    print()
    print("=" * 70)
    print("BLEU")
    print("=" * 70)

    print(
        f"BLEU: "
        f"{bleu.score:.4f}"
    )


    meteor_scores = []

    for reference, prediction in zip(
        references,
        predictions,
    ):

        meteor_scores.append(

            meteor_score(
                [reference.split()],
                prediction.split(),
            )

        )

    print()
    print("=" * 70)
    print("METEOR")
    print("=" * 70)

    print(
        f"METEOR: "
        f"{statistics.mean(meteor_scores):.4f}"
    )


    print()
    print("=" * 70)
    print("BERTScore")
    print("=" * 70)

    P, R, F1 = bertscore(

        predictions,

        references,

        lang="en",

        verbose=True,

    )

    print(
        f"BERTScore F1: "
        f"{F1.mean().item():.4f}"
    )

    reference_lengths = [
        len(x.split())
        for x in references
    ]

    prediction_lengths = [
        len(x.split())
        for x in predictions
    ]

    print()
    print("=" * 70)
    print("LENGTH STATISTICS")
    print("=" * 70)

    print(
        f"Reference mean words: "
        f"{statistics.mean(reference_lengths):.2f}"
    )

    print(
        f"Prediction mean words: "
        f"{statistics.mean(prediction_lengths):.2f}"
    )

    print(
        f"Reference median words: "
        f"{statistics.median(reference_lengths):.2f}"
    )

    print(
        f"Prediction median words: "
        f"{statistics.median(prediction_lengths):.2f}"
    )

    run_name = Path(args.prediction_file).stem.replace("_predictions", "")

    csv_file = "evaluation/hyperparameter_results.csv"

    write_header = not Path(csv_file).exists()

    with open(csv_file, "a", newline="") as f:

        writer = csv.writer(f)

        if write_header:

            writer.writerow(
                [
                    "Run",
                    "ROUGE1",
                    "ROUGE2",
                    "ROUGEL",
                    "BLEU",
                ]
            )

        writer.writerow(
            [
                run_name,
                round(statistics.mean(rouge1_f1), 4),
                round(statistics.mean(rouge2_f1), 4),
                round(statistics.mean(rougeL_f1), 4),
                round(bleu.score, 4),
            ]
        )

    print(f"\nSaved metrics to {csv_file}")

if __name__ == "__main__":
    main()
