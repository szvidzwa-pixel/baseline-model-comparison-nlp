# Baseline Model Comparison and Reproducible NLP Deployment

Baseline Model Comparison and Reproducible NLP Deployment is a lightweight machine learning project that compares two classical NLP baselines on a short-text spam detection task and packages the best-performing pipeline behind a repeatable command-line workflow.

The repository is intentionally structured like a small production-minded ML handoff:

- reproducible environment setup
- deterministic data generation with no manual download step
- config-driven training pipeline
- side-by-side baseline evaluation
- tracked artifacts for metrics and figures
- serialized model output for simple inference deployment

## Core story

This project is built around one practical question:

**How do you compare baseline NLP classifiers in a way that is easy to reproduce, easy to explain, and easy to run again on another machine?**

That question drives the design choices in the repository:

- the task is binary text classification: `ham` vs `spam`
- text is represented with TF-IDF features
- the baseline comparison uses two standard production-friendly models:
  - Multinomial Naive Bayes
  - Logistic Regression
- the workflow writes artifacts that make the comparison visible instead of implicit
- the winning model is serialized and exposed through a CLI prediction command

## Why this project matters

Many ML repositories look complete but are fragile in practice. They depend on hidden notebook state, undocumented downloads, or environment assumptions that make them hard to run outside the original author’s machine.

This project focuses on the opposite outcome:

**A reviewer should be able to clone the repository, install the dependencies, run one command, and reproduce the core outputs without editing code.**

That makes the repository useful in two ways:

- as a baseline NLP modeling example
- as a demonstration of reproducible ML packaging and lightweight deployment discipline

## What the project does

The end-to-end workflow:

1. Generates a deterministic SMS-style dataset locally
2. Profiles label balance and text-length characteristics
3. Splits the data with a fixed random seed
4. Vectorizes the message text with TF-IDF
5. Trains both baseline models on the same split
6. Evaluates each model on held-out data
7. Saves comparison tables, plots, and a narrative results summary
8. Selects the best model by F1 score
9. Serializes the winning pipeline with `joblib`
10. Supports new-message inference through the CLI

## Project highlights

- Task: binary short-text NLP classification
- Labels: `ham`, `spam`
- Feature representation: unigram and bigram TF-IDF
- Baselines compared:
  - Multinomial Naive Bayes
  - Logistic Regression
- Evaluation outputs:
  - accuracy
  - precision
  - recall
  - F1
  - ROC-AUC
  - PR-AUC
  - confusion matrices
- Deployment output:
  - serialized best model
  - runnable `predict` command
- Reproducibility strategy:
  - pinned dependency versions
  - deterministic local dataset generation
  - config-driven settings
  - zero manual data-fetch step

## Results

The current deterministic run produces a credible but non-trivial baseline comparison. The synthetic benchmark intentionally includes overlap and light label noise, so the models are not evaluated on a perfectly separable toy dataset.

Current held-out results:

- Dataset rows: `300`
- Ham messages: `176`
- Spam messages: `124`
- Best model: `multinomial_nb`
- Accuracy: `0.9200`
- Precision: `0.8788`
- Recall: `0.9355`
- F1: `0.9062`
- ROC-AUC: `0.9391`
- PR-AUC: `0.8972`

The small performance gap between the models is useful here. It shows that the project is doing actual comparison work rather than presenting a trivial benchmark where every reasonable classifier gets a perfect score.

See:

- `outputs/metrics/model_comparison.csv`
- `outputs/metrics/model_metrics.json`
- `outputs/metrics/results_summary.md`

## Repository layout

```text
baseline-model-comparison-nlp/
├── configs/defaults.json
├── datasets/
│   └── sms_spam_dataset.csv
├── docs/figures/
├── outputs/
│   ├── figures/
│   ├── metrics/
│   └── model/
├── reports/
│   └── project_brief.md
├── src/baseline_nlp/
│   ├── cli.py
│   ├── config.py
│   ├── dataset.py
│   ├── evaluation.py
│   ├── modeling.py
│   └── pipeline.py
├── tests/
├── main.py
├── requirements.txt
└── run_end_to_end.py
```

## Quickstart

### 1. Clone the repository

```bash
git clone git@github.com:szvidzwa-pixel/baseline-model-comparison-nlp.git
cd baseline-model-comparison-nlp
```

### 2. Create and activate a virtual environment

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the full pipeline

```bash
python run_end_to_end.py
```

You can also run:

```bash
python main.py
```

Both commands execute the same default end-to-end workflow.

## Reproducibility block

This is the core command sequence a reviewer can run from a clean machine:

```bash
git clone git@github.com:szvidzwa-pixel/baseline-model-comparison-nlp.git
cd baseline-model-comparison-nlp
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python run_end_to_end.py
python main.py predict --text "free entry in a weekly prize draw, text YES to claim now"
python main.py predict --text "can you send me the notes from class tonight?"
```

Expected outcome:

- the dataset is generated locally
- both models are trained and evaluated
- metrics and figures are written to `outputs/`
- the best model is saved to `outputs/model/best_model.joblib`
- the `predict` command returns a spam-like label for the first example and a ham-like label for the second

## One-line Reproducible Run

```bash
git clone git@github.com:szvidzwa-pixel/baseline-model-comparison-nlp.git ; cd baseline-model-comparison-nlp ; pip install -r requirements.txt ; python run_end_to_end.py
```

Recommended virtual-environment version:

```bash
git clone git@github.com:szvidzwa-pixel/baseline-model-comparison-nlp.git ; cd baseline-model-comparison-nlp ; python3 -m venv .venv ; source .venv/bin/activate ; pip install -r requirements.txt ; python run_end_to_end.py
```

## CLI usage

### Run the full workflow

```bash
python main.py
python main.py run
python run_end_to_end.py
```

### Generate the dataset only

```bash
python main.py generate-data
```

### Train and evaluate the baselines

```bash
python main.py train
```

### Predict on new text

```bash
python main.py predict --text "urgent your account qualifies for a free reward"
python main.py predict --text "please send the updated slides after the meeting"
```

## Example outputs

After a successful run, the repository writes:

- `datasets/sms_spam_dataset.csv`
- `outputs/metrics/dataset_profile.json`
- `outputs/metrics/model_metrics.json`
- `outputs/metrics/model_comparison.csv`
- `outputs/metrics/results_summary.md`
- `outputs/metrics/sample_predictions.csv`
- `outputs/model/best_model.joblib`
- `outputs/figures/class_distribution.png`
- `outputs/figures/text_length_distribution.png`
- `outputs/figures/confusion_matrix_multinomial_nb.png`
- `outputs/figures/confusion_matrix_logistic_regression.png`

Tracked copies of the core figures are also written to `docs/figures/` so the visual outputs are visible directly on GitHub.

## Visual outputs

### Dataset overview

![Class distribution](docs/figures/class_distribution.png)

![Text length distribution](docs/figures/text_length_distribution.png)

### Model evaluation

![Naive Bayes confusion matrix](docs/figures/confusion_matrix_multinomial_nb.png)

![Logistic Regression confusion matrix](docs/figures/confusion_matrix_logistic_regression.png)

## Configuration

The project is configured through [`configs/defaults.json`](configs/defaults.json).

Key settings:

- `random_seed`: controls dataset generation and the train/test split
- `test_size`: holdout set size
- `selection_metric`: model-selection metric for the saved best model
- `tfidf.ngram_range`: vectorizer n-gram coverage
- `tfidf.max_features`: vocabulary cap
- `models.multinomial_nb.alpha`: smoothing for Naive Bayes
- `models.logistic_regression.C`: regularization strength for Logistic Regression

## Design choices

### Why generate the dataset locally

The strongest reproducibility choice in the repository is eliminating the manual data-download step. A deterministic generator makes the run path predictable, reduces setup friction, and guarantees that reviewers evaluate the same benchmark.

### Why TF-IDF

TF-IDF is a clean and widely used baseline representation for sparse text classification. It is easy to explain, computationally efficient, and appropriate for short-message NLP tasks.

### Why Multinomial Naive Bayes

Multinomial Naive Bayes is one of the most standard text-classification baselines. It often performs well on sparse count-like or TF-IDF features and gives a strong lightweight comparison point.

### Why Logistic Regression

Logistic Regression is a reliable linear baseline for NLP classification and is frequently strong on sparse feature spaces. It provides a useful benchmark against Naive Bayes while remaining simple to deploy and explain.

### Why save a serialized model

A repository that only trains models is incomplete from a deployment perspective. Saving the winning pipeline and exposing a `predict` interface demonstrates the handoff from experimentation to a basic reproducible inference workflow.

## Deployment perspective

This is not a production service, but it is designed to reflect production habits:

- the training configuration is explicit
- the best model is saved as a deployable artifact
- the inference path is separate from training
- outputs are written to stable locations
- the repo documents a clean cold-start path for another user

In a larger version of this project, the next natural steps would be:

- replace the synthetic generator with an externally versioned dataset source
- add cross-validation and threshold tuning
- package the predictor behind a REST API
- add experiment tracking and model version metadata
- include containerization for environment portability

## Testing

Run the test suite with:

```bash
pytest
```

The tests cover:

- configuration loading
- deterministic dataset generation
- end-to-end pipeline execution

## Project brief

For a short narrative summary suitable for portfolio context, see [reports/project_brief.md](reports/project_brief.md).

## Public repository URL

`https://github.com/szvidzwa-pixel/baseline-model-comparison-nlp`
