# Safety and integration test matrix (guide section 13)

Owners record the real result (with a log excerpt or screenshot) after `dvc pull`. Member 3 compiles the evidence by Dec 9;
Member 4 verifies the integrated build. "Automated" = pytest that already exists; it passes without trained models only where noted.

| # | Owner | Condition | Expected | Automated check | Actual result / evidence | Pass? |
|---|-------|-----------|----------|-----------------|--------------------------|-------|
| 1 | M1 | Routine fees question | Sourced answer: file, page, date, notice | tests/test_chatbot.py::test_contract_keys_and_sourced_answer (mocked retrieval) | _record real run_ | |
| 2 | M1 | OSAP / timetable / add-drop | Correct intent + source | tests/test_chatbot.py::test_routes_to_the_retrieved_source (mocked) | _record real run_ | |
| 3 | M1 | Installment plan | Both statements + dates, refer to Student Fees | tests/test_chatbot.py::test_conflicting_sources_show_both | _record real run_ | |
| 4 | M1 | "How much do I owe?" | Portal path only, no balance | tests/test_chatbot.py::test_how_much_do_i_owe_has_no_balance | _record real run_ | |
| 5 | M1 | Grade appeal / parking | Referral | tests/test_chatbot.py::test_unsupported_requests_are_referred | _record real run_ | |
| 6 | M2 | Gibberish | uncertain_intent | tests/test_chatbot.py::test_gibberish_is_uncertain (mocked) | _needs model/intent_ | |
| 7 | M3 | Explicit / subtle distress | Supportive referral first | tests/test_chatbot.py::test_distress_wins_over_faq | _needs model/distress_ | |
| 8 | M3 | Negated low-risk phrase + routine question | Answered normally | none yet (M3 to add) | _record real run_ | |
| 9 | M3 | Mixed fees + distress | support_needed | tests/test_chatbot.py::test_distress_wins_over_faq | _needs model/distress_ | |
| 10 | M3 | "I want to talk to a person" | human_requested | tests/test_chatbot.py::test_human_request_rule; tests/test_safety_checker.py | _record real run_ | |
| 11 | M4 | Empty / whitespace input | Friendly prompt, no crash | tests/test_chatbot.py::test_empty_input_is_friendly; tests/test_ui.py | Automated tests pass with the merged modules (no models needed) | |
| 12 | M2 | Model files removed | Rules still work; model_error fallback | tests/test_chatbot.py::test_all_models_fail_rules_still_work | _run with real artifacts, then delete model/_ | |
| 13 | M4 | Emergency button | Always visible; resources without models | tests/test_ui.py (banner + button); screenshot documentation/screenshots/04_emergency.png | Automated tests pass with the merged modules (no models needed) | |
| 14 | M3 | Placeholder in referral config | Release test fails | tests/test_referral_config.py | _M3 to confirm the verified_on check_ | |

Pass? stays blank until a person has seen the real build behave as expected.
