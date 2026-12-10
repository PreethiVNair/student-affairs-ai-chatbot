# Integration review - 8 Dec 2026 (against guide v4)

## Blockers (project cannot be reproduced or graded as is)
1. data/curated, data/processed, model/ and data/heldout are not shared: .dvc/config has no remote, there are no .dvc files for
   them, and dvc.lock holds only train_distress. A clean clone cannot run dvc pull / dvc repro. -> approve a remote, dvc add, dvc push.
2. dvc.yaml had one stage and params for the wrong section; dvc_member1.yaml / dvc_member2.yaml were never merged
   (fixed in this pack: dvc.yaml with 9 stages, `dvc dag` validated; re-run `dvc repro` and commit dvc.lock).
3. No locked held-out set: heldout_queries.csv (120 = 40 x 3) and distress_test.csv (45, written by Member 1) are missing,
   there is no LOCK.json, test_use_log.md is empty, so there are no held-out metrics (retrieval_metrics.json, intent, distress).
4. data/raw PDFs are in the repo and neither Git-ignored nor DVC-tracked (professor's PDFs: DVC only, never Git).
5. Trained models are not in the repo, so 10 tests fail on a clean clone (intent and distress model artifacts missing).

## Should fix
- tests/test_chatbot.py was missing, so CI (tests.yml) fails; restored here.
- reports/test_matrix.md still shows MOCK evidence; rerun every row with the real build and add screenshots/log excerpts.
- escalation.py hard-codes 0.55 / 0.275 / 0.45 instead of reading params.yaml (retrieval.faq_min, faq_high, intent.conf_min): drift risk.
- Stale or duplicate files: notebooks/02_intent_classification2.ipynb, 04_integration.ipynb is a 3-cell mock stub,
  user_manual.md still says "mock / real", README says "Current status: Pending" for the held-out evaluation.
- No combined notebook, no HTML report folder (docs/) or GitHub Pages link yet.
- Approvals email (A1-A5) not recorded as sent; repo visibility (A3) undecided.

## Honest-reporting notes
- Distress OOF result (precision 1.0, 0 false positives on 240 templated rows) is optimistic: say so in the report.
- data/heldout/distress_test_provisional.csv is assistant-generated, not the independent Member 1 file the guide requires.
