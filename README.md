# Arabic–English Code-Switching Analyzer 


[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)
[![Python Version](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-red.svg)](https://streamlit.io/)


A multitask NLP project for analyzing Arabic–English code-switched text. The project explores **word-level Language Identification (LID)**, **tweet-level Arabic Sentiment Classification**, and a **shared-encoder Multitask Learning model**. It also includes an interactive Colab application with documentation-based Retrieval-Augmented Generation (RAG), alongside an implemented robustness-study experiment.

> **Project Note:** The three models solve different tasks and use different datasets. Their evaluation scores should be interpreted within each task, not as a direct leaderboard.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Models and Results](#models-and-results)
- [Methodology](#methodology)
- [Datasets](#datasets)
- [Repository Contents](#repository-contents)
- [Checkpoints](#checkpoints)
- [Getting Started](#getting-started)
- [Bonus Components](#bonus-components)
- [Limitations and Responsible Use](#limitations-and-responsible-use)
- [Reproducibility Notes](#reproducibility-notes)
- [References](#references)

## Project Overview

The project addresses two complementary NLP tasks:

1. **Language Identification (LID):** Predicts a language label for every token in mixed Arabic–English text.
2. **Sentiment Classification:** Predicts one sentiment label for an entire tweet.

A third experiment combines both tasks using a shared MARBERTv2 encoder with separate task-specific output heads.

## Models and Results

| Model | Task | Dataset | Held-out Test Results |
|---|---|---|---|
| **Model 1 — Scratch Transformer** | Token-level LID | Arabizi Corpus | **Macro-F1: 0.8385** · Accuracy: 0.8781 |
| **Model 2 — Fine-tuned MARBERTv2** | Tweet-level Sentiment | ArSAS | **Macro-F1: 0.8381** · Accuracy: 0.8473 |
| **Model 3 — Multitask MARBERTv2** | LID + Sentiment | Generated Team Sample | **LID Macro-F1: 1.000** · **Sentiment Macro-F1: 1.000** |

### Important Interpretation of Results

- **Model 1:** Maps Arabizi and Arabic-script tokens to `Arabic`, English tokens to `English`, and French/shared/other tokens to `other`.
- **Model 2:** Predicts `negative`, `neutral`, or `positive` for an entire tweet.
- **Model 3:** Predicts token-level `ARABIC`, `ENGLISH`, or `ARABIZI`, alongside tweet-level sentiment.
- Model 3's near-perfect scores were obtained on a generated team sample. They should not be interpreted as evidence of generalization to naturally occurring social-media content.
- The datasets, label inventories, and evaluation setups differ. Comparisons should therefore remain task-specific.

## Model 1 — Transformer from Scratch

A PyTorch Transformer sequence tagger developed from scratch for token-level language identification.

**Implementation Highlights**
- Custom attention and multi-head attention components.
- Transformer encoder layers and masking implemented in PyTorch.
- Word embeddings combined with character-level features.
- Baseline, character-feature, and normalization variants.
- Model selection based on validation macro-F1.

**Selected Configuration**
- Word Embedding Dimension: 96
- Character Embedding Dimension: 24
- Transformer Dimension: 128
- Attention Heads: 4
- Encoder Layers: 2
- Feed-Forward Dimension: 256
- Dropout: 0.15
- Optimizer: AdamW
- Learning Rate: `3e-4`
- Maximum Training Duration: 8 epochs with early stopping.

**Test Performance**
- Macro-F1: **0.8385**
- Accuracy: **0.8781**

The evaluation also includes per-class metrics and error analysis by script and proximity to language switches.

## Model 2 — Fine-tuned MARBERTv2

A three-class Arabic sentiment classifier built by fine-tuning [`UBC-NLP/MARBERTv2`](https://huggingface.co/UBC-NLP/MARBERTv2).

**Implementation Highlights**
- Hugging Face tokenizer and pretrained MARBERTv2 encoder.
- Maximum sequence length: 128 subwords.
- AdamW optimizer with a learning rate of `2e-5`.
- Training for up to 4 epochs.
- Early stopping based on validation macro-F1.
- Sentiment labels: `negative`, `neutral`, and `positive`.

**Test Performance**
- Macro-F1: **0.8381**
- Accuracy: **0.8473**

The published Hugging Face dataset version contains one labeled split. Therefore, the notebook creates reproducible, fixed-seed, stratified 70/15/15 train/validation/test partitions rather than using an official dataset test partition.

## Model 3 — Shared-Encoder Multitask MARBERTv2

A multitask model that fine-tunes a pretrained MARBERTv2 encoder and attaches two task-specific heads:

- A token-classification head for language identification.
- A sequence-classification head for tweet sentiment.

**Label Sets**
- LID: `ARABIC`, `ENGLISH`, `ARABIZI`
- Sentiment: `negative`, `neutral`, `positive`

**Experiment Variants**

1. **Baseline:** No normalization and no character features.
2. **Normalization Only.**
3. **Character Features Only.**

The fourth factorial combination (normalization and character features together) was not run.

The experiment validates token/tag alignment, groups identical normalized texts to prevent duplicates from crossing data partitions, and uses train/validation/test splits. The tokenizer's `word_ids` mapping aligns subword tokens with word-level labels.

**Reported Results on the Generated Team Sample**

| Variant | LID Test Macro-F1 | Sentiment Test Macro-F1 |
|---|---:|---:|
| Normalization Only | **1.0000** | **1.0000** |
| Character Features Only | 0.2766 | 0.1756 |

These results describe performance on the constructed sample only, not real-world deployment performance.

## Methodology

### Data Preparation and Evaluation

- **Model 1:** Uses an 80/10/10 train/validation/test split with seed `42`.
- **Model 2:** Uses stratified 70/15/15 partitions from the single labeled ArSAS split.
- **Model 3:** Validates labels and token alignment, groups identical normalized texts before splitting, and evaluates three experiment variants.

The notebooks include data inspection, distribution analysis, duplicate checks where relevant, loss-history tracking, test metrics, confusion matrices, and error examples.

### Evaluation Metrics

The project reports:
- Accuracy
- Macro-F1

Macro-F1 is particularly useful when class frequencies differ because it gives each class equal weight in the final average.

## Datasets

| Dataset | Used For | Description |
|---|---|---|
| [HaifaCLG Arabizi Corpus](https://github.com/HaifaCLG/Arabizi) | Model 1 | Public manually word-annotated Arabizi corpus. |
| [ArSAS Dataset](https://huggingface.co/datasets/Qanadil/ArSAS_An_Arabic_Speech-Act_and_Sentiment_Corpus_of_Tweets) | Model 2 | Arabic speech-act and sentiment corpus of tweets. |
| Team Sample | Model 3 | Generated sample accepted by the instructor. |

## Repository Contents

```text
.
├── model1_scratch.ipynb
├── model2_finetuned.ipynb
├── model3_multitask_fast.ipynb
├── notebooks/
│   └── Option1_Interactive_App_RAG.ipynb
└── research_bonus/
    └── robustness/
        └── robustness_study.ipynb
```

This tree highlights the main project notebooks and experiment components.

## Checkpoints

The trained checkpoints are stored in Google Drive folders and require access to the corresponding Google account.

| Model | Google Drive Folder ID |
|---|---|
| Model 1 — Scratch LID | `1xdvkQJiGx3VymHEZug98h9KlBXw2iD_1` |
| Model 2 — MARBERTv2 Sentiment | `1HtnU8o_HCcw4RLhxzSorrUQPFHhOw4a0` |
| Model 3 — Multitask MARBERTv2 | `1SSBlUG5I84EW7lXSSCCkePHn7nMlIJYI` |

**Saved Artifacts**
- Model 1: PyTorch state and vocabulary artifacts.
- Model 2: Hugging Face model and tokenizer, training history, metrics, and test predictions.
- Model 3: Selected state dictionary, metadata, ablation results, and training histories.

Mount or download the relevant folder before inference. Follow the corresponding notebook's inference cells for the exact loading procedure.

## Getting Started

### Requirements

The notebooks were executed in a notebook runtime and install their dependencies in their own setup cells.

The project uses:

- Python 3.10 or later
- PyTorch
- Transformers
- Hugging Face Hub
- pandas and NumPy
- scikit-learn
- Matplotlib and seaborn
- Notebook-specific helper libraries

A CUDA-enabled GPU is recommended for faster training, but CPU execution is also possible. Internet access is required to download datasets and pretrained models.

### Running the Notebooks

1. Open the notebooks in Google Colab or a compatible Jupyter environment.
2. Run the setup cells to install dependencies.
3. Execute the notebooks from top to bottom in this order:
   - `model1_scratch.ipynb`
   - `model2_finetuned.ipynb`
   - `model3_multitask_fast.ipynb`
4. Model 1 downloads the annotated corpus.
5. Model 2 fetches ArSAS and the pretrained MARBERTv2 checkpoint.
6. Model 3 prompts you to upload the team CSV file.
7. For inference, mount or download the relevant Google Drive checkpoint folder.

**Reproducibility:** The notebooks set random seeds to `42`. Keep train/validation/test separation intact, and do not use test-set results to select hyperparameters or checkpoints.

> There is currently no `requirements.txt` file or fully standalone local command-line entry point in the supplied notebook set.

## Bonus Components

### 1. Interactive Colab Application and Documentation-Based RAG

Notebook: [`notebooks/Option1_Interactive_App_RAG.ipynb`](notebooks/Option1_Interactive_App_RAG.ipynb)

This notebook provides a Colab/Gradio interface that loads the three trained checkpoints from Google Drive.

**Features**
- Accepts user-provided text.
- Runs supported model/task combinations.
- Displays model outputs.
- Includes a documentation-grounded RAG assistant.
- Provides retrieved snippets and citations.
- Includes an abstention path when documentation does not support an answer.

The notebook uses a small local FLAN-T5 generator with an extractive fallback.

Run it in Colab with Google Drive access and a GPU runtime. The generated Gradio sharing URL remains available only while the Colab session is running.

The interface respects each model's capabilities: Model 1 supports LID, Model 2 supports sentiment, and Model 3 supports both.

### 2. Research Bonus — Robustness Study

Notebook: [`research_bonus/robustness/robustness_study.ipynb`](research_bonus/robustness/robustness_study.ipynb)

The robustness experiment implements a controlled translation-swap test on the fixed Model 1 test split.

**Experiment Workflow**
- Uses the public MUSE English–Arabic bilingual lexicon.
- Replaces eligible Arabic-labeled tokens at requested rates from 0% to 50%.
- Updates the gold labels after each eligible replacement.
- Reports token accuracy and macro-F1.
- Saves a degradation plot and CSV results.
- Checks lexicon coverage and stops if vocabulary matching is insufficient.

**Execution Status:** The experiment is implemented but has not yet been executed in Colab. No robustness scores are claimed.

### 3. Dataset Release Status

The instructor-approved team sample used by Model 3 is generated data. The project does not claim that it is a human-annotated dataset release, and it does not report an inter-annotator agreement statistic.

## Limitations and Responsible Use

- The LID corpus combines several original annotation categories into three broad classes, losing distinctions such as French and shared words.
- Training data may not cover all Arabizi conventions, Arabic dialects, regional spelling styles, named entities, or social-media platforms.
- ArSAS contains class imbalance; the positive class has fewer examples than the negative and neutral classes.
- Model 2's held-out evaluation uses notebook-created partitions rather than an official test partition.
- Model 3's generated sample produces near-perfect scores, but these results do not establish performance on naturally occurring mixed-language posts.
- The models should not be used for consequential decisions without validation on representative, independently labeled data.

## Reproducibility Notes

Results may vary with external dataset and model availability, library versions, and runtime hardware.

For formal reproduction:
- Record Python and package versions.
- Record runtime and hardware details.
- Preserve the provided data splits and random seeds.
- Keep test data separate from model selection.
- Follow the preprocessing and checkpoint-loading code in each notebook.

AI assistance used during development or writing must be disclosed in the submitted report and repository in accordance with the course integrity rules.

## References

1. **Course Assignment Brief:** NLP Final Project assignment brief.
2. **Arabizi Corpus:** [HaifaCLG/Arabizi](https://github.com/HaifaCLG/Arabizi).
3. **ArSAS Dataset:** [Qanadil/ArSAS on Hugging Face](https://huggingface.co/datasets/Qanadil/ArSAS_An_Arabic_Speech-Act_and_Sentiment_Corpus_of_Tweets).
4. **ArSAS Research Paper:** [Arabic Speech-Act and Sentiment Corpus of Tweets](http://lrec-conf.org/workshops/lrec2018/W30/pdf/22_W30.pdf).
5. **MARBERTv2:** [UBC-NLP/MARBERTv2](https://huggingface.co/UBC-NLP/MARBERTv2).
6. **Transformers Documentation:** [Hugging Face Transformers](https://huggingface.co/docs/transformers/index).
