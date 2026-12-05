# Data Provenance and Data Quality

## Project Information

- Course: CSCN8010
- Project: AI-Enhanced Self-Service Portal for Student Affairs
- Group: Group 5
- Responsibility: Member 1 - Data, NLP and FAQ Retrieval

## 1. Original Data Sources

The chatbot knowledge base was developed using two
instructor-provided Winter 2024 FAQ documents.

The documents contain seven pages and 29 FAQ records.

PyMuPDF was used to extract textual information and
embedded hyperlinks from the source documents.

## 2. Data Transformation

The data preparation pipeline includes:

1. PDF text extraction.
2. FAQ question and answer identification.
3. Data cleaning and curation.
4. Intent label assignment.
5. Source metadata preservation.
6. Duplicate and conflicting record identification.
7. Intent seed generation.
8. NLP preprocessing.
9. Data augmentation.
10. Dataset validation.

## 3. Generated Datasets

| Dataset | Records | Purpose |
|---|---:|---|
| faq_extracted.csv | 7 | Page-level text extraction |
| faq_candidates.csv | 29 | Initial FAQ records |
| faq_reviewed.csv | 29 | Reviewed knowledge base |
| intent_seeds.csv | 199 | Original synthetic intent queries |
| intent_dataset.csv | 597 | Augmented intent training dataset |
| distress_test.csv | 45 | Independent distress evaluation draft |

## 4. AI-Assisted Data Generation

The 199 intent seed queries were generated with AI
assistance based on the original FAQ topics.

The generated queries are labelled as llm_assisted to
maintain transparent data provenance.

An additional 398 query variations were generated
programmatically using controlled data augmentation.

These variations are labelled as noise.

AI-assisted generation was permitted by the instructor
for the intent dataset.

The distress test messages were also prepared with AI
assistance. Permission for AI-assisted independent test
examples must be confirmed separately.

## 5. Data Augmentation

The following augmentation techniques were applied:

- Lowercase transformations.
- Punctuation variations.
- Controlled spelling mistakes.

A fixed random seed of 42 supports reproducible results.

Original queries and their generated variations retain
the same seed_id.

## 6. Data Leakage Prevention

StratifiedGroupKFold with five folds is used to keep
queries from the same seed group together.

The validation results confirmed zero overlapping seed
groups between training and validation folds.

Independent held-out queries are not used during
retrieval configuration or threshold selection.

## 7. Structural Data Quality Results

- 29 FAQ records.
- 199 unique intent seed groups.
- 597 processed intent queries.
- Six intent categories.
- Zero empty intent queries.
- Zero completely duplicated intent records.
- Two conflicting FAQ source entries.
- 45 synthetic distress test messages.
- Zero empty or duplicate distress test messages.

## 8. Manual Review Status

| Review Activity | Status |
|---|---|
| Structural FAQ validation | Completed |
| Intent seed structural validation | Completed |
| Data augmentation validation | Completed |
| Group-based leakage validation | Completed |
| Manual comparison of all FAQ answers with original PDFs | Confirmation pending |
| Manual verification of AI-assisted query labels | Confirmation pending |
| Official current reference resource identification | Completed using AI-assisted web research |
| Individual historical hyperlink verification | Pending |
| Distress test independent review | Pending |
| Held-out test dataset locking | Pending |

Review statuses must be updated only after the
corresponding activity has actually been completed.

## 9. Privacy and Ethical Considerations

- No real student records are used.
- Synthetic queries do not contain identifiable student data.
- Restricted source documents are not published without permission.
- Historical FAQ information is preserved.
- Distress classification is used for routing, not medical diagnosis.
- Independent test messages are protected from model tuning.

## 10. Limitations

Synthetic queries may not fully represent real student
communication patterns.

The FAQ knowledge base is small and contains historical
information.

Data augmentation increases the number of records but
does not necessarily introduce independent semantic diversity.

Independent evaluation is required before drawing
conclusions about real-world system performance.