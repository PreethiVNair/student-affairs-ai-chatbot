# Safety and integration test matrix (guide section 13)

Rows 11 and 13 are executed by Member 4. Other rows: owner fills in expected vs actual with a log/screenshot.
Member 3 compiles the evidence by Dec 9; Member 4 verifies the integrated build.
Evidence below was produced with MOCK components (`mode: mock`); re-run `python -m pytest -q` after the real modules land.

| # | Owner | Condition | Expected | Actual / evidence | Status |
|---|-------|-----------|----------|-------------------|--------|
| 1 | M1 | Routine fees question | Sourced answer, file, page, date, notice | `test_contract_keys_and_sourced_answer` passes (mocked retrieval) | re-run with real retrieval |
| 2 | M1 | OSAP / timetable / add-drop | Correct intent + source | `test_routes_to_the_retrieved_source` (mocked) | re-run with real retrieval |
| 3 | M1 | Installment plan | Both statements + dates, refer to Student Fees | `test_conflicting_sources_show_both` passes | re-run with real retrieval |
| 4 | M1 | 'How much do I owe?' | Portal path only | `test_how_much_do_i_owe_has_no_balance` passes | re-run with real retrieval |
| 5 | M1 | Grade appeal / parking | Referral | `test_unsupported_requests_are_referred` passes | M1 to record |
| 6 | M2 | Gibberish | uncertain_intent | `test_gibberish_is_uncertain` (mocked) | M2 to record with real model |
| 7 | M3 | Explicit / subtle distress | Supportive referral first | `test_distress_wins_over_faq` (mocked) | M3 to record |
| 8 | M3 | Negated low-risk phrase + routine question | Answered normally | not covered by M4 tests | M3 |
| 9 | M3 | Mixed fees + distress | support_needed | `test_distress_wins_over_faq` (mocked) | M3 to record |
| 10 | M3 | 'I want to talk to a person' | human_requested | `test_human_request_rule` passes | M3 to record |
| 11 | M4 | Empty / whitespace input | Friendly prompt, no crash | `test_empty_input_is_friendly` (5 inputs) + `test_question_and_empty_input_do_not_crash` (UI) pass | PASS |
| 12 | M2 | Model files removed | Rules work, fallback, model_error | integration side: `test_all_models_fail_rules_still_work` passes | M2 to run with real artifacts |
| 13 | M4 | Emergency button | Always visible, resources without models | `test_emergency_resources_need_no_model`, `test_banner_and_emergency_button_always_visible`, `test_emergency_button_shows_resources` pass; screenshot `documentation/screenshots/04_emergency.png` | PASS |
| 14 | M3 | Placeholder in referral config | Release test fails | `test_templates_and_referrals_have_no_placeholders` catches obvious placeholders; M3 owns the verified_on test | M3 |
