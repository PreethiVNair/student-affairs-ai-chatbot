# User manual

Start: `python -m streamlit run app.py`, open the printed local URL.

![Home](screenshots/01_home.png)
The yellow banner reminds you the FAQ content is from Winter 2024. The sidebar shows the mode: "real" when the project modules are in use ("mock" only appears while placeholder modules are used during development). If a model file is missing, normal questions are referred to a Student Success Advisor and the emergency button still works.

## Ask a question
Type in the box at the bottom and press Enter. A routine question gets the FAQ answer with its source file, page, date
and a historical-content notice.

![Sourced answer](screenshots/02_sourced_answer.png)

## Referrals
When the bot is unsure, the topic is unsupported, two FAQs conflict, or it detects distress or you ask for a person,
it shows a referral with the reason (e.g. `out_of_scope`, `conflicting_sources`, `support_needed`,
`human_requested`) instead of guessing. It never claims an advisor was contacted.

![Referrals](screenshots/03_referrals.png)

## Emergency resources
The red sidebar button is always visible and works even if every model fails. It lists 911 and the 988 Suicide Crisis
Helpline (Canada).

![Emergency](screenshots/04_emergency.png)

Empty messages get a friendly prompt. "How was this produced?" shows non-sensitive diagnostics. Messages exist only in
the browser session; "Clear conversation" removes them. Do not type student IDs or account details.
