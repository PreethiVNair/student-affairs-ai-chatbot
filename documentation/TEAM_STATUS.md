# Team status (update before submission)

## Done
- Merged pipeline in `dvc.yaml` (9 stages); thresholds are read from `params.yaml`.
- Chatbot flow, Streamlit UI with always-visible emergency button, referral reasons, template answers with sources.
- Tests and CI (`.github/workflows/tests.yml`), README with participants, install, run and user manual summary.
- Professor PDFs are not in the repository (`*.pdf` and `data/raw/` ignored).

## Still to do (cannot be done from the repository alone)
1. Held-out files: collect `data/heldout/heldout_queries.csv` (120) and `distress_test.csv` (45) from the teammates who wrote them, review, then `python -m src.lock_heldout --lock`.
2. Run the held-out evaluation ONCE (`dvc repro evaluate_intent evaluate_distress`, and retrieval after uncommenting its stage) and record it in `reports/test_use_log.md`.
3. Fill the "Actual result / Pass?" columns of `reports/test_matrix.md` from a real run, with screenshots or log excerpts.
4. Choose and add the DVC remote (`dvc remote add -d teamremote <URL>`), `dvc push`, and commit `dvc.lock`.
5. Run `notebooks/04_integration.ipynb` with the encoder fetched, keep its outputs, commit.
6. Replace the `[FULL NAME]` placeholders in `README.md`; confirm repository visibility and that the instructor is invited.
7. Clean-clone test on another machine, then submit the link.

## Honest-reporting notes
- Distress results on 240 templated rows are optimistic; say so in the report and slides.
- Retrieval numbers (53.64% Top-1, 92% out-of-scope rejection, 30% supported acceptance) are development-only.
- `data/heldout/distress_test_provisional.csv`, if present, is assistant-generated and is not the independent test file.
