import json
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


TRAIN_FILE = Path("data/MixSub-SciHigh_train_FIRE.csv")
TEST_FILE = Path("data/MixSub-SciHigh_test_FIRE(Masked).csv")

OUTPUT_FILE = Path(
    "predictions/task1_run2_similarity_retrieval.jsonl"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 3


print("=" * 70)
print("TASK 1 RUN 2 — SIMILARITY RETRIEVAL")
print("=" * 70)

train = pd.read_csv(TRAIN_FILE, encoding="cp1252")
test = pd.read_csv(TEST_FILE, encoding="cp1252")

print("Training rows:", len(train))
print("Test rows:", len(test))


train_abstracts = train["Abstract"].fillna("").astype(str).tolist()
test_abstracts = test["Abstract"].fillna("").astype(str).tolist()

print()
print("Loading embedding model:")
print(MODEL_NAME)

model = SentenceTransformer(MODEL_NAME)

print()
print("Encoding training abstracts...")

train_embeddings = model.encode(
    train_abstracts,
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True,
)

train_embeddings = train_embeddings.astype("float32")

print("Training embedding shape:", train_embeddings.shape)


print()
print("Building FAISS index...")

dimension = train_embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)
index.add(train_embeddings)

print("FAISS index size:", index.ntotal)


print()
print("Encoding test abstracts...")

test_embeddings = model.encode(
    test_abstracts,
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True,
)

test_embeddings = test_embeddings.astype("float32")

print("Test embedding shape:", test_embeddings.shape)


print()
print(f"Finding top {TOP_K} similar training abstracts...")

scores, indices = index.search(test_embeddings, TOP_K)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:

    for test_i in range(len(test)):

        neighbors = []

        for rank in range(TOP_K):

            train_i = int(indices[test_i, rank])
            score = float(scores[test_i, rank])

            neighbors.append({
                "rank": rank + 1,
                "train_index": train_i,
                "train_filename": str(
                    train.iloc[train_i]["Filename"]
                ),
                "similarity": score,
                "abstract": train.iloc[train_i]["Abstract"],
                "highlights": train.iloc[train_i]["Highlights"],
            })

        row = {
            "test_index": test_i,
            "test_filename": str(test.iloc[test_i]["Filename"]),
            "test_abstract": test.iloc[test_i]["Abstract"],
            "neighbors": neighbors,
        }

        f.write(json.dumps(row, ensure_ascii=False) + "\n")


print()
print("=" * 70)
print("FIRST 5 RETRIEVALS")
print("=" * 70)

for test_i in range(min(5, len(test))):

    print()
    print("-" * 70)
    print(
        f"TEST {test_i} | "
        f"Filename={test.iloc[test_i]['Filename']}"
    )

    for rank in range(TOP_K):

        train_i = int(indices[test_i, rank])
        score = float(scores[test_i, rank])

        print(
            f"  Rank {rank + 1}: "
            f"Train index={train_i}, "
            f"Filename={train.iloc[train_i]['Filename']}, "
            f"Similarity={score:.4f}"
        )

        print(
            "  Training highlights:",
            train.iloc[train_i]["Highlights"]
        )


print()
print("=" * 70)
print("RETRIEVAL COMPLETE")
print("=" * 70)
print("Output:", OUTPUT_FILE)
print("Rows:", len(test))
print("Top-K:", TOP_K)
print("=" * 70)
