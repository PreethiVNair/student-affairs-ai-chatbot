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

#### Main Implementation Files

| File | Purpose |
|---|---|
| `src/fetch_encoder.py` | Download and save the pretrained encoder |
| `src/embeddings.py` | Generate DistilBERT embeddings |
| `src/train_utils.py` | Shared model training and evaluation utilities |
| `src/intent_classifier.py` | Define the MLP architecture |
| `src/train_intent.py` | Train and evaluate intent classifiers |
| `src/inference.py` | Load trained models and predict intents |
| `src/evaluate_intent.py` | Independent held-out evaluation |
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

### 3. Distress Detection - Member 3

The distress detection component identifies messages that may require additional human support.

It combines a