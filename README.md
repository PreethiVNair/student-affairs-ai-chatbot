# Student Affairs AI Chatbot (CSCN8010, Group 5, Option 1)

Educational proof of concept: answers routine student questions from the Winter 2024 FAQ PDFs (updated December 2023)
and refers complex, unsupported or distress-related messages to a human Student Success Advisor. FAQ content is
historical: always confirm on the official Conestoga College pages. It is not a clinical tool, only displays
information, and never contacts anyone on a student's behalf.

Pipeline: Streamlit UI -> input validation and safety rules -> distress classifier -> intent classifier (DistilBERT +
head) -> TF-IDF FAQ retrieval -> decision gate (`src/escalation.py`) -> sourced template answer or referral
(`src/chatbot.py`, `configs/templates.yaml`). The sidebar emergency button needs no model. See `documentation/user_manual.md`.

## Group participants (Group 5, CSCN8010)

| Member | Name | Main work |
|---|---|---|
| Member 1 | Arya Vinodbhai Patel | Data preparation, FAQ knowledge base, TF-IDF retrieval, retrieval evaluation |
| Member 2 | Asangika Hettiarachchi | DistilBERT intent classifier (MLP head), baselines, intent evaluation |
| Member 3 | Preethi Vasudevan Nair | Distress detector, safety rules, escalation reason codes |
| Member 4 | Alamir Ibrahim | Chatbot response flow, Streamlit UI, integration, tests, documentation |

Instructor: Islam Mahmoud. Course: CSCN8010 Foundations of Machine Learning Frameworks, Conestoga College.

## How the chatbot works (user manual summary)

1. Start the app (`python -m streamlit run app.py`) and type a question in the box at the bottom.
2. A routine question (fees, timetable, financial aid, withdrawal, account) gets a template answer with its source file, page and date.
3. If the bot is unsure, the topic is unsupported, two FAQs conflict, you ask for a person, or distress is detected, it shows a referral to a Student Success Advisor with the reason, instead of guessing.
4. The red sidebar emergency button is always visible and lists 911 and the 988 Suicide Crisis Helpline, even if every model fails.
5. Messages stay in the browser session only; "Clear conversation" removes them. Do not type student IDs or account details.

Full guide with screenshots: `documentation/user_manual.md`.

## Install
```
git clone <TEAM_REPOSITORY_URL> && cd student-affairs-ai-chatbot
py -3.11 -m venv .venv && .venv\Scripts\Activate.ps1      # Linux/macOS: python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
```
## Get data and models
**Option A (no DVC, enough to run the app):** the two small trained models (`model/intent`, `model/distress`) and the reviewed FAQ file (`data/curated/faq_reviewed.csv`) are committed. Fetch the pretrained encoder once (needs internet): `python -m src.fetch_encoder`. Then run the app below.

**Option B (full reproduction with DVC):**
`data/raw`, `data/curated`, `data/heldout`, `data/distress` and `model/` are not in Git. The owner tracks them once:
`git rm -r --cached data/raw data/heldout` then `dvc add data/raw data/curated data/heldout data/distress && dvc push`.
```
dvc remote add -d teamremote <APPROVED_REMOTE_URL>   # once; credentials stay local, never in Git
dvc pull                                             # teammates and graders (owner runs dvc push)
dvc repro                                            # rebuild stages;  dvc dag shows the pipeline
```
## Run and test
```
python -m streamlit run app.py
python -m pytest -q                       # member tests that need model/ or data/ fail until dvc pull
python -m src.lock_heldout --status       # held-out and distress test files: what exists, reviewed, locked
```
## Limitations and provenance
- About 25 FAQ entries and synthetic queries: scores describe this PoC only, not real-world accuracy.
- F16 (registrar) and F27 (Student Fees) conflict on installment plans: the bot shows both statements with dates and refers.
- The distress results (near-perfect precision and recall on 240 synthetic, templated messages) are optimistic: they show the pipeline works, not how it would perform on real student messages.
- Retrieval numbers (Top-1 53.64%, Top-3 78.93%, 92% out-of-scope rejection, 30% supported acceptance) are development results. The held-out result is reported separately once it has been run (see `reports/test_use_log.md`).
- Held-out files are written by teammates who also train models; the lock (`data/heldout/LOCK.json`, `reports/test_use_log.md`) is a process rule.
- No student IDs, account details or real distress messages are stored or logged.

## Troubleshooting
`ModuleNotFoundError: src` -> run from the repo root. Missing model or data file -> `dvc pull`. PowerShell blocks
activation -> `.venv\Scripts\python.exe -m pip ...`. Offline demo -> run `dvc repro fetch_encoder` once beforehand.

---

## Intent Classification – Member 2

The intent classification component identifies the category
of a student's question using natural language processing
and machine learning.

### Supported Intent Categories

- Financial Aid (`financial_aid`)
- Fees and Payments (`fees_payments`)
- Timetable and Courses (`timetable_courses`)
- Account and Portal Privacy (`account_portal_privacy`)
- Withdrawal and Refund (`withdrawal_refund`)
- Out of Scope (`out_of_scope`)

### Model Architecture

Two models are implemented and compared:

1. Baseline: TF-IDF with Logistic Regression.
2. Final model: Frozen DistilBERT encoder with a
   Multi-Layer Perceptron (MLP).

The DistilBERT encoder generates 768-dimensional embeddings
using masked mean pooling. The MLP contains a hidden layer
with 128 neurons, ReLU activation, dropout and an output
layer with six intent classes.

### Development Evaluation Results

The models are evaluated using stratified five-fold
grouped cross-validation on 597 development questions.

| Metric | Logistic Regression | DistilBERT + MLP |
|---|---:|---:|
| Accuracy | 82.47% | 86.08% |
| Macro Precision | 83.59% | 83.88% |
| Macro Recall | 77.48% | 82.06% |
| Macro F1-score | 78.68% | 81.58% |

The DistilBERT + MLP model is selected based on its
development performance.

The selected confidence threshold is 0.55. Questions
predicted as out of scope or below the confidence
threshold are referred for further assistance.

### Main Implementation Files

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
| `dvc.yaml` | Merged DVC pipeline (all members) |

### Running the Intent Classification Component

Install the project dependencies in an activated
virtual environment:

```bash
python -m pip install -r requirements.txt
```

Download the pretrained encoder if the saved encoder
artifacts are unavailable:

```bash
python -m src.fetch_encoder
```

Train the intent classification models if the saved
model artifacts are unavailable:

```bash
python -m src.train_intent
```

The processed intent dataset must be available before
training. Existing trained models should be reused
when available.

### Example Prediction

```python
from src.inference import predict_intent

result = predict_intent("How can I apply for OSAP?")
print(result)
```

The prediction function returns a dictionary containing
the predicted intent and its confidence score.

### Testing

Run the training, inference and evaluation utility tests:

```bash
python -m pytest tests/test_train_utils.py tests/test_intent.py tests/test_evaluate_intent.py -v
```

Current test results: 16 passed, 0 failed.

### Independent Held-out Evaluation

The final held-out evaluation will be performed using
120 reviewed questions after the dataset is locked.

The saved models will be evaluated without retraining
or additional hyperparameter tuning.

Current status: Pending until the held-out files are locked (`python -m src.lock_heldout --status`); every run is recorded in `reports/test_use_log.md`.

### Limitations

- Limited and imbalanced development dataset.
- Generated question variations may not fully represent
  real student questions.
- Withdrawal and refund questions remain challenging.
- Confidence scores are not calibrated probabilities.
- Development results are not independent test results.
- The chatbot is an educational proof of concept and
  uses historical FAQ information.