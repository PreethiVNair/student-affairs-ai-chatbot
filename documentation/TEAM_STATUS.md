# Team status - 7 Dec 2026 (from student-affairs-ai-chatbot-main_1.zip)

## Member 4 tasks (guide section 10)
| # | Task | Status |
|---|------|--------|
| 1 | Repo, README, .gitignore, requirements, stubs, approvals email, CI | Repo/.gitignore existed. Fixed: requirements.txt was UTF-16 with no streamlit; README had only Member 2's section; CI added. Approvals email = draft, a human must send it. |
| 2 | Streamlit app | Was missing: added app.py + src/ui.py (always-visible sidebar emergency button, banner, history in session state, no logging). |
| 3 | src/chatbot.py + templates.yaml | Was missing: added, wired to the real src.faq_retrieval / inference / distress_predictor / escalation and the real referral.yaml. |
| 4 | 40 held-out queries + 15 distress messages, lock | Written (data/heldout/heldout_member4.csv, distress_test_member4.csv). NOT locked: needs reviewers and the other files. |
| 5 | dvc.yaml / params.yaml / remote | dvc.yaml has only train_distress; merge dvc_member1.yaml and dvc_member2.yaml, add evaluate stages, configure remote, push/pull/repro on 2nd machine. |
| 6-8 | Test matrix, manual, clean clone, freeze | Draft rows 11 and 13, manual with screenshots; real-model runs wait for dvc pull. |

## Held-out lock checklist (python -m src.lock_heldout --status)
- heldout_member2.csv, heldout_member3.csv: not in the zip.
- distress_test_member{1or3}.csv: 2 more files of 15 messages each (or one finished distress_test.csv with 45 rows).
- Each file needs a `reviewer` (another member) before locking. Member 1 reviews distress labels, Member 2 reviews Member 4's intent file.
- data/heldout is git-ignored: share via `dvc add data/heldout`, then lock.

## Notes for others
- M3: evaluate_distress.py reads distress_test_provisional.csv; switch to distress_test.csv after the lock.
- M2: evaluate_intent.py needs the `reviewer` column; the lock tool keeps it.
- M1: retrieval scores on plain wording are low (e.g. "When is my tuition due?" top score 0.19 < faq_min 0.275), so many valid questions refer. Tune on training data only.
