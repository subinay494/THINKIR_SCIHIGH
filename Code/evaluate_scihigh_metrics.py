import argparse
import json
import statistics

import nltk
import sacrebleu
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from bert_score import score as bert_score

from comet import download_model, load_from_checkpoint


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prediction_file",
        required=True,
    )

    args = parser.parse_args()

    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)

    references = []
    predictions = []

    with open(
        args.prediction_file,
        "r",
        encoding="utf-8",
    ) as f:

        for line in f:

            row = json.loads(line)

            references.append(
                row["reference"].strip()
            )

            predictions.append(
                row["prediction"].strip()
            )

    print(f"Examples: {len(predictions)}")

    scorer = rouge_scorer.RougeScorer(
        [
            "rouge1",
            "rouge2",
            "rougeL",
        ],
        use_stemmer=True,
    )

    rouge1 = []
    rouge2 = []
    rougeL = []

    for ref, pred in zip(
        references,
        predictions,
    ):

        scores = scorer.score(
            ref,
            pred,
        )

        rouge1.append(
            scores["rouge1"].fmeasure
        )

        rouge2.append(
            scores["rouge2"].fmeasure
        )

        rougeL.append(
            scores["rougeL"].fmeasure
        )

    bleu = sacrebleu.corpus_bleu(
        predictions,
        [references],
    )

    meteor_scores = []

    for ref, pred in zip(
        references,
        predictions,
    ):

        meteor_scores.append(
            meteor_score(
                [ref.split()],
                pred.split(),
            )
        )

    print("\nComputing BERTScore...")

    _, _, F1 = bert_score(
        predictions,
        references,
        lang="en",
        model_type="microsoft/deberta-xlarge-mnli",
        verbose=True,
    )

    bertscore_value = F1.mean().item()

    print("\nLoading COMET model...")

    model_path = download_model(
        "Unbabel/wmt22-comet-da"
    )

    model = load_from_checkpoint(
        model_path
    )

    comet_inputs = []

    for ref, pred in zip(
        references,
        predictions,
    ):

        comet_inputs.append(

            {

                "src": ref,
                "mt": pred,
                "ref": ref,

            }

        )

    print("Computing COMET...")

    try:

        comet_output = model.predict(

            comet_inputs,

            batch_size=8,

            accelerator="cuda",

            devices=[0],

        )

    except Exception:

        try:

            comet_output = model.predict(

                comet_inputs,

                batch_size=8,

                gpus=1,

            )

        except Exception:

            comet_output = model.predict(

                comet_inputs,

                batch_size=8,

            )

    comet_value = comet_output.system_score

    print()
    print("=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)

    print(
        f"ROUGE-1   : {statistics.mean(rouge1):.4f}"
    )

    print(
        f"ROUGE-2   : {statistics.mean(rouge2):.4f}"
    )

    print(
        f"ROUGE-L   : {statistics.mean(rougeL):.4f}"
    )

    print(
        f"BLEU      : {bleu.score:.4f}"
    )

    print(
        f"METEOR    : {statistics.mean(meteor_scores):.4f}"
    )

    print(
        f"BERTScore : {bertscore_value:.4f}"
    )

    print(
        f"COMET     : {comet_value:.4f}"
    )

import os

metrics = {

    "examples": len(predictions),

    "rouge1": statistics.mean(rouge1),

    "rouge2": statistics.mean(rouge2),

    "rougeL": statistics.mean(rougeL),

    "bleu": bleu.score,

    "meteor": statistics.mean(meteor_scores),

    "bertscore": bertscore_value,

    "comet": comet_value,

}

metrics_file = (
    os.path.splitext(args.prediction_file)[0]
    + "_metrics.json"
)

with open(
    metrics_file,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        metrics,
        f,
        indent=4,
    )

print()
print(f"Metrics saved to {metrics_file}")

if __name__ == "__main__":

    main()
