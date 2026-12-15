# Student Affairs AI Chatbot (CSCN8010, Group 5, Option 1)

## Project Overview

The Student Affairs AI Chatbot is an educational proof of concept designed to assist students with routine academic and administrative questions while reducing the workload of Student Success Advisors.

The chatbot answers questions using information extracted from the Winter 2024 FAQ PDFs (updated December 2023) and refers complex, unsupported or distress-related messages to a human Student Success Advisor.

The FAQ content is historical and should always be confirmed using the official Conestoga College website. The chatbot is not a clinical tool, only displays information, and never contacts anyone on a student's behalf.

## Group Participants

| Member | Name | Main Work |
|---|---|---|
| Member 1 | Arya Vinodbhai Patel | Data preparation, FAQ knowledge base, TF-IDF retrieval and retrieval evaluation |
| Member 2 | Preethi Vasudevan Nair | DistilBERT intent classifier, MLP architecture, baseline comparison and intent evaluation |
| Member 3 | Asangika Hettiarachchi | Distress detection, safety rules and distress evaluation |
| Member 4 | Alamir Ibrahim | Chatbot response flow, Streamlit UI, integration, testing and documentation |

**Instructor:** Islam Mahmoud

**Course:** CSCN8010 - Foundations of Machine Learning Frameworks

**Institution:** Conestoga College

## System Architecture

The chatbot integrates natural language processing, machine learning, information retrieval and rule-based safety mechanisms.

The main application workflow is:

1. Student enters a question through the Streamlit interface.
2. Input validation checks the submitted message.
3. The distress classifier identifies potential distress-related messages.
4. The intent classifier identifies the category of the question.
5. TF-IDF and cosine similarity retrieve relevant FAQ entries.
6. The decision gate considers safety rules, intent confidence and retrieval relevance.
7. The chatbot provides a sourced template answer or refers the student to a human advisor.

The emergency resources button provides direct access to support information without requiring a model prediction.

Main integration files:

- `app.py`
- `src/chatbot.py`
- `src/escalation.py`
- `src/ui.py`
- `configs/templates.yaml`

## How the Chatbot Works

1. Start the application using `python -m streamlit run app.py`.
2. Enter a question in the chat interface.
3. Supported questions receive template-based answers with the source document, page number and date.
4. Unsupported questions, low-confidence predictions, conflicting FAQ information, requests for human assistance and distress-related messages are referred to a Student Success Advisor.
5. The red emergency resources button provides information about emergency services, including 911 and the 988 Suicide Crisis Helpline.
6. Students can clear the conversation using the Clear Conversation option.

Users should not enter student IDs, account details or other sensitive personal information.

The complete user guide is available in `documentation/user_manual.md`.

## Installation

### Windows PowerShell

```powershell
git clone https://github.com/PreethiVNair/student-affairs-ai-chatbot.git
cd student-affairs-ai-chatbot
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Linux/macOS

```bash
git clone https://github.com/PreethiVNair/student-affairs-ai-chatbot.git
cd student-affairs-ai-chatbot
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Get Data and Models

### Option A - Run the Application Using Existing Models

The project uses the following trained model artifacts and reviewed FAQ data:

- `model/intent`
- `model/distress`
- `data/curated/faq_reviewed.csv`

Download the pretrained DistilBERT encoder if it is not already available:

```bash
python -m src.fetch_encoder
```

An internet connection is required when downloading the encoder for the first time.

Existing trained models should be reused when available. Retraining is not required for running the application.

### Option B - DVC Pipeline

DVC is used to organize the machine learning workflow, dependencies, model artifacts and evaluation outputs.

A shared DVC remote is not configured in the current project setup. Therefore, `dvc pull` cannot be relied upon to retrieve missing artifacts.

Team members with the required source datasets and artifacts can use the DVC pipeline to reproduce the training workflow.

View the pipeline structure:

```bash
python -m dvc dag
```

Check the pipeline status:

```bash
python -m dvc status
```

Full pipeline reproduction requires the necessary datasets, dependencies and model artifacts.

## Run the Application

From the project root directory:

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal to access the chatbot.

## Machine Learning Components

### 1. Data Preparation and FAQ Retrieval - Member 1

The FAQ knowledge base was created using historical Conestoga College FAQ documents.

The data preparation process includes:

- Extracting FAQ questions and answers from PDF documents.
- Cleaning and reviewing extracted information.
- Assigning FAQ identifiers and intent categories.
- Preserving source document information, page numbers and dates.
- Preparing labelled questions for intent classification.
- Comparing different text representations for FAQ retrieval.

The retrieval component uses TF-IDF to represent text numerically and cosine similarity to identify relevant FAQ entries.

Four retrieval configurations were compared.

| Configuration | Top-1 Accuracy | Top-3 Accuracy |
|---|---:|---:|
| Questions only | 43.10% | 65.90% |
| Questions with stop words removed | 41.95% | 70.50% |
| Questions and answers | 53.64% | 78.93% |
| Questions and answers with stop words removed | 48.28% | 77.39% |

The questions-and-answers configuration achieved the highest Top-1 and Top-3 accuracy among the evaluated configurations.

The relevance gate prioritizes cautious responses rather than returning potentially incorrect answers.

These results represent development evaluation and not independent held-out performance.

### 2. Intent Classification - Member 2

The intent classification component identifies the category of a student's question using natural language processing and machine learning.

#### Supported Intent Categories

- Financial Aid (`financial_aid`)
- Fees and Payments (`fees_payments`)
- Timetable and Courses (`timetable_courses`)
- Account and Portal Privacy (`account_portal_privacy`)
- Withdrawal and Refund (`withdrawal_refund`)
- Out of Scope (`out_of_scope`)

#### Model Architecture

Two models are implemented and compared:

1. Baseline: TF-IDF with Logistic Regression.
2. Final model: Frozen DistilBERT encoder with a Multi-Layer Perceptron (MLP).

The DistilBERT encoder generates 768-dimensional contextual embeddings using masked mean pooling.

The MLP classifier consists of:

- Input layer with 768 features.
- Hidden layer with 128 neurons.
- ReLU activation.
- Dropout for regularization.
- Output layer with six intent classes.
- Softmax probabilities during inference.

The pretrained DistilBERT encoder is frozen, and only the classification head is trained.

The training process uses cross-entropy loss, the Adam optimizer, balanced class weights and early stopping.

#### Development Evaluation Results

The models were evaluated using stratified five-fold grouped cross-validation on 597 development questions belonging to 199 groups.

Grouped cross-validation helps prevent related question variations from appearing in both training and validation folds.

| Metric | Logistic Regression | DistilBERT + MLP |
|---|---:|---:|
| Accuracy | 82.47% | 86.08% |
| Macro Precision | 83.59% | 83.88% |
| Macro Recall | 77.48% | 82.06% |
| Macro F1-score | 78.68% | 81.58% |

The DistilBERT + MLP model was selected based on its development performance.

Compared with the baseline, the final model improved accuracy by 3.61 percentage points and macro F1-score by 2.90 percentage points.

The selected confidence threshold is 0.55. Questions predicted as out of scope or below the confidence threshold are referred for further assistance.

#### Provisional Held-out Evaluation Results

The saved models were evaluated on 80 questions (40 from each of Members 2 and 4), without retraining or changing the confidence threshold. The dataset passed the implemented training-overlap and near-duplicate checks. Forty questions have reviewer entries; peer review and locking remain incomplete.

| Metric | Logistic Regression | DistilBERT + MLP |
|---|---:|---:|
| Accuracy | 85.00% | 90.00% |
| Macro Precision | 88.94% | 91.36% |
| Macro Recall | 84.54% | 89.62% |
| Macro F1-score | 85.38% | 89.84% |

At the existing confidence threshold of 0.55:

| Routing Metric | Result |
|---|---:|
| Confidence coverage | 90.00% |
| Accuracy among confident predictions | 94.44% |
| Supported question coverage | 87.88% |
| Out-of-scope rejection | 100.00% |
| Correct routing rate | 83.33% |

At the intent routing stage, 58 questions proceeded to retrieval and 22 were referred. These are not end-to-end answer accuracy results.

Reports: `reports/provisional_intent/`.

#### Main Implementation Files

| File | Purpose |
|---|---|
| `src/fetch_encoder.py` | Download and save the pretrained encoder |
| `src/embeddings.py` | Generate DistilBERT embeddings |
| `src/train_utils.py` | Shared model training and evaluation utilities |
| `src/intent_classifier.py` | Define the MLP architecture |
| `src/train_intent.py` | Train and evaluate intent classifiers |
| `src/inference.py` | Load trained models and predict intents |
| `src/evaluate_intent.py` | Independent held-out evaluation (requires locked data) |
| `src/evaluate_intent_provisional.py` | Provisional held-out evaluation |
| `notebooks/02_intent_classification.ipynb` | Implementation documentation and analysis |
| `dvc.yaml` | Integrated DVC pipeline |

#### Running the Intent Classification Component

Download the pretrained encoder if the saved encoder artifacts are unavailable:

```bash
python -m src.fetch_encoder
```

Train the intent classification models only if the saved model artifacts are unavailable:

```bash
python -m src.train_intent
```

The processed intent dataset must be available before training.

#### Example Prediction

```python
from src.inference import predict_intent

result = predict_intent("How can I apply for OSAP?")
print(result)
```

The prediction function provides the predicted intent and its confidence score.

#### Component Testing

```bash
python -m pytest tests/test_train_utils.py tests/test_intent.py tests/test_evaluate_intent.py -v
```

The earlier intent component test run completed with 16 passed and zero failed tests.

#### Intent Classification Limitations

- Limited and imbalanced development dataset.
- Generated question variations may not fully represent real student questions.
- Withdrawal and refund questions remain challenging.
- Confidence scores are not calibrated probabilities.
- Development results are not independent test results.
- Provisional results are exploratory; final independent evaluation remains pending.

### 3. Distress Detection - Member 3

The distress detection component identifies messages that may require additional human support.

It combines a trained distress classifier with rule-based safety checks to identify messages that may require referral. The selected model threshold is 0.80. The component is not a clinical diagnostic tool.

#### Development Evaluation Results

The development dataset contains 240 synthetic distress and non-distress messages. The following binary F1-scores were obtained during development:

| Approach | Binary F1-score |
|---|---:|
| Rules only | 11.24% |
| TF-IDF + Logistic Regression | 91.33% |
| DistilBERT neural classifier | 95.81% |

At the selected development threshold, the neural model detected 80 of 84 positive messages (95.24% recall), with four false negatives and no false positives.

#### Provisional Evaluation Results

Two separate 45-message datasets were evaluated using the existing model and safety rules. They are reported separately, not pooled.

| Metric | Earlier provisional ML | Earlier ML + rules | Candidate ML | Candidate ML + rules |
|---|---:|---:|---:|---:|
| Accuracy | 95.56% | 97.78% | 91.11% | 91.11% |
| Precision | 93.75% | 94.12% | 90.91% | 90.91% |
| Recall | 93.75% | 100.00% | 90.91% | 90.91% |
| Binary F1-score | 93.75% | 96.97% | 90.91% | 90.91% |

The earlier provisional synthetic dataset is separate from the team's candidate held-out dataset. The candidate dataset passed the implemented training-overlap check; 43 of 45 messages have reviewer entries and the dataset is not locked.

For the candidate dataset, both approaches produced 20 true positives, 21 true negatives, two false positives and two false negatives. Safety rules did not recover the two missed distress messages in this evaluation. Indirect distress, figurative language and references to past distress remain challenging. No model or threshold changes were made using these results.

| File | Purpose |
|---|---|
| `src/distress_predictor.py` | Distress inference |
| `src/safety_checker.py` | Rule-based safety checks |
| `src/evaluate_distress.py` | Earlier provisional evaluation |
| `src/evaluate_distress_candidate.py` | Candidate dataset evaluation |
| `reports/provisional_distress_metrics.json` | Earlier evaluation metrics |
| `reports/provisional_distress_predictions.csv` | Earlier predictions |
| `reports/candidate_distress_metrics.json` | Candidate evaluation metrics |
| `reports/candidate_distress_predictions.csv` | Candidate predictions |

Neither evaluation establishes clinical validity or guarantees detection of distress in real student messages.

### 4. Application Integration - Member 4

The Streamlit application integrates input validation, distress detection, intent classification, FAQ retrieval and escalation. Supported questions with sufficiently relevant FAQ evidence receive sourced template answers. Safety concerns, uncertain predictions, unsupported requests and conflicting information are referred to human assistance. The emergency resources button is available without a model prediction.

## Testing and Verification

Run the automated tests from the project root:

```bash
python -m pytest tests/ -q
```

The final automated test run after the latest code changes completed with 98 passed, 3 skipped and zero failed tests in 20.16 seconds. Skipped tests are not counted as passed tests.
Manual application checks covered a supported part-time OSAP question, an unsupported laptop repair question, a simulated distress message and the emergency resources button. These checks demonstrate application behavior, not statistical accuracy.

The local DVC graph was inspected and contained seven active stages. Full pipeline reproduction has not been verified. A shared DVC remote is not configured.

## Evaluation Status and Limitations

- FAQ retrieval metrics are development results; independent retrieval evaluation remains pending.
- Provisional intent evaluation used 80 questions; provisional candidate distress evaluation used 45 messages.
- Peer review and dataset locking remain incomplete. The official intent evaluator has been updated to match the revised dataset size of 80 questions. The official final independent evaluation remains pending until peer review and dataset locking are completed.
- Training-overlap checks reduce detectable duplication but do not establish semantic independence or real-world representativeness.
- The FAQ documents are historical and the chatbot is an educational proof of concept, not a clinical tool or replacement for professional advice.
- Future work includes updating FAQ sources, completing independent evaluation with representative data, improving retrieval and distress detection, and verifying full DVC reproduction.

## Project Documentation

- [Published HTML report](https://preethivnair.github.io/student-affairs-ai-chatbot/)
- [GitHub repository](https://github.com/PreethiVNair/student-affairs-ai-chatbot)
- `notebooks/01_data_preparation.ipynb`
- `notebooks/02_intent_classification.ipynb`
- `notebooks/03_distress_detection.ipynb`
- `notebooks/04_integration.ipynb`
- `documentation/user_manual.md`
