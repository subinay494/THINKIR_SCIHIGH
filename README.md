# THINKIR at SciHigh 2026

Prompting-based systems for **Research Highlight Generation** and **Scientific Title Generation**, submitted by the THINKIR team to the SciHigh 2026 shared task.

## Overview

This repository accompanies our paper describing THINKIR's participation in two SciHigh 2026 subtasks:

1. **Research Highlight Generation**: generate concise, point-wise highlights from scientific paper abstracts.
2. **Scientific Title Generation**: generate a paper title from its abstract.

We used a **prompting-based approach with large language models and no task-specific fine-tuning**.

## Approach

| Subtask | Model(s) | Method |
|---|---|---|
| Highlight generation | GPT-5.6 Luna | Prompted to produce concise, point-wise summaries from abstracts |
| Title generation | Kimi K3, Qwen3-32B | Few-shot prompting with five abstract–title examples drawn from the SpringerSSAT training set |

## Results

Evaluation metric: **ROUGE-L F1**.

| Subtask | Test Set | Our System | ROUGE-L F1 | Best System |
|---|---|---|---|---|
| Highlight generation | MixSub-SciHigh | GPT-5.6 Luna | 0.2175 | 0.2421 |
| Title generation | SpringerSSAT | Kimi K3 | 0.3691 | 0.3792 |

### Submission verification

We compared our local prediction records with the submitted files and confirmed **exact agreement** for:

- all **1,840** highlight outputs
- all **348** title outputs in each submitted run

## Datasets

- **MixSub-SciHigh**: test set for highlight generation
- **SpringerSSAT**: source of the few-shot examples (training set) and the title generation test set

## Repository Structure

```
.
├── prompts/          # Prompt templates for highlights and titles
├── predictions/      # Local prediction records and submitted runs
├── scripts/          # Generation and evaluation scripts
├── README.md
└── requirements.txt
```

> Adjust this section to match your actual repository layout.

## Usage

```bash
# Clone the repository
git clone https://github.com/[your-username]/[repo-name].git
cd [repo-name]

# Install dependencies
pip install -r requirements.txt

# Run highlight generation
python scripts/generate_highlights.py

# Run title generation
python scripts/generate_titles.py
```

> Replace the commands above with your actual scripts. You will also need API access or credentials for the models used.

## Limitations

Our evaluation relies on a single automatic metric (ROUGE-L F1), which captures lexical overlap and may not fully reflect the quality of scientific text generation. We discuss this limitation in more detail in the paper.



## Contact

THINKIR Team: sn24ms237@iiserkol.ac.in
