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
| `dvc_member2.yaml` | Proposed DVC stages for team integration |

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

Current status: Pending.

### Limitations

- Limited and imbalanced development dataset.
- Generated question variations may not fully represent
  real student questions.
- Withdrawal and refund questions remain challenging.
- Confidence scores are not calibrated probabilities.
- Development results are not independent test results.
- The chatbot is an educational proof of concept and
  uses historical FAQ information.