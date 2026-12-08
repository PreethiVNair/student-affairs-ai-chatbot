from pathlib import Path

import pandas as pd

from src.preprocessing import TextPreprocessor


ROOT = Path(__file__).resolve().parents[1]


class IntentSeedGenerator:
    """
    Generates AI-assisted seed queries for the
    student affairs intent classification dataset.
    """

    SEED_QUERIES = {

        # Financial Aid

        "F01": [
            "What are the requirements for OSAP?",
            "Who qualifies for OSAP funding?",
            "Am I eligible to receive OSAP?",
            "Can full-time students receive government student aid?",
            "How can I check my OSAP eligibility?",
            "What conditions must I meet to qualify for OSAP?"
        ],

        "F02": [
            "Can part-time students receive OSAP?",
            "Is OSAP available for part-time studies?",
            "Can I get financial aid while studying part time?",
            "Does OSAP support part-time college students?",
            "I study part time, can I apply for OSAP?",
            "Is there an OSAP option for a reduced course load?"
        ],

        "F03": [
            "Where can I submit my OSAP application?",
            "How do I start applying for OSAP?",
            "What is the process for applying for OSAP?",
            "Where do I apply for OSAP online?",
            "I need help starting my OSAP application.",
            "How can I complete an OSAP application?"
        ],

        "F04": [
            "What should I do after submitting my OSAP application?",
            "Are there additional steps after applying for OSAP?",
            "Where do I upload my OSAP supporting documents?",
            "What happens after my OSAP application is submitted?",
            "Do I need to provide documents after applying for OSAP?",
            "What are the next steps in my OSAP application process?"
        ],

        "F05": [
            "How can I complete my MSFAA?",
            "Where do I sign my student financial aid agreement?",
            "What do I need to do to finish the MSFAA?",
            "How do I complete the Master Student Financial Aid Agreement?",
            "Do I need to complete the MSFAA before receiving funding?",
            "Is the financial aid agreement required for my OSAP funding?"
        ],

        "F06": [
            "When is the deadline to apply for OSAP?",
            "How late can I submit my OSAP application?",
            "What is the OSAP application submission deadline?",
            "Is there a final date for submitting OSAP documents?",
            "When should I finish applying for OSAP?",
            "Can I still apply for OSAP before the application closes?"
        ],

        "F07": [
            "Do I need a new OSAP application every year?",
            "Does my OSAP application renew automatically?",
            "Should I apply for OSAP again next academic year?",
            "Do returning students need to reapply for OSAP?",
            "Can I reuse my previous year's OSAP application?",
            "How often must I submit a new OSAP application?"
        ],

        "F08": [
            "How long does OSAP processing normally take?",
            "Where can I track my OSAP application status?",
            "How do I know if my OSAP application has been approved?",
            "Why is my OSAP application still being processed?",
            "How can I check the progress of my student funding application?",
            "When can I expect my OSAP application to be processed?"
        ],

        "F09": [
            "Do OSAP students still need to pay a tuition deposit?",
            "Is the tuition deposit required when applying for OSAP?",
            "Can OSAP cover my initial tuition deposit?",
            "Do I have to pay a deposit before receiving OSAP?",
            "Am I exempt from the deposit if I apply for OSAP?",
            "Does applying for financial aid remove the tuition deposit requirement?"
        ],

        "F10": [
            "Can my tuition payment be deferred if I receive OSAP?",
            "Can I wait for OSAP before paying my tuition?",
            "Will OSAP approval postpone my tuition payment?",
            "How does tuition deferral work for OSAP students?",
            "Can my fees remain unpaid until OSAP funding arrives?",
            "What happens to my tuition fees after OSAP approval?"
        ],

        "F11": [
            "How can I apply for student awards?",
            "Where can I find scholarship applications?",
            "How do I apply for college bursaries?",
            "Where are student award applications available?",
            "When can I submit an application for college awards?",
            "How can I access financial awards through the Student Portal?"
        ],

        # Account, Portal and Privacy

        "F12": [
            "Can my parents access information about my student account?",
            "How can I authorize someone to discuss my student records?",
            "Can another person contact the college on my behalf?",
            "How do I give permission to share my student information?",
            "Where can I find the consent form for releasing personal information?",
            "Can my family receive information about my college account?"
        ],

        "F13": [
            "I cannot log into the Student Portal.",
            "Why am I unable to access my student forms?",
            "How can I recover access to my college account?",
            "Who can help me with Student Portal login problems?",
            "My student account is locked, what should I do?",
            "I am having authentication problems accessing the Student Portal."
        ],

        # Fees and Payments

        "F14": [
            "Where can I download my tuition payment receipt?",
            "How can I view my payment history?",
            "Where can I get proof of my college fee payment?",
            "How do I access receipts in the Student Portal?",
            "Can I view the details of a completed tuition payment?",
            "Where are my payment receipts stored?"
        ],

        "F15": [
            "How can I pay my college tuition fees?",
            "What payment methods does the college accept?",
            "Where can I submit my tuition payment?",
            "Can I make my tuition payment online?",
            "What are the available options for paying college fees?",
            "How do I send a tuition payment to the college?"
        ],

        "F16": [
            "Can I request an extension for my tuition payment?",
            "Does the college offer tuition installment plans?",
            "Can I pay my college fees in multiple installments?",
            "Is it possible to extend my fee payment deadline?",
            "Can I arrange to pay tuition at a later date?",
            "What options are available if I cannot pay tuition all at once?"
        ],

        "F17": [
            "Where can I check my remaining Winter 2024 balance?",
            "How do I calculate the amount I owe for the winter semester?",
            "Where can I view my outstanding tuition fees?",
            "How can I find the amount still due for Winter 2024?",
            "How do I separate winter fees from future semester fees?",
            "Where can I see my remaining winter tuition balance?"
        ],

        # Withdrawals and Refunds

        "F18": [
            "How can I request a tuition refund?",
            "Where can I submit a refund application?",
            "What is the process for getting my college fees refunded?",
            "How long does the tuition refund process take?",
            "Where can I access the refund request form?",
            "How do I apply to receive my tuition money back?"
        ],

        # Timetable and Courses

        "F19": [
            "Why is my class timetable unavailable?",
            "What requirements must I complete to see my timetable?",
            "Why has my student schedule not appeared?",
            "Could outstanding tuition fees prevent timetable access?",
            "Do I need to upload my student card photo before accessing my timetable?",
            "Why is my course schedule missing from the Student Portal?"
        ],

        "F20": [
            "My timetable is not opening in the Student Portal.",
            "How can I open my class schedule?",
            "Why does nothing happen when I click my timetable?",
            "Could my browser pop-up blocker stop my timetable from opening?",
            "What should I do if my schedule window will not display?",
            "How can I troubleshoot problems viewing my timetable?"
        ],

        "F21": [
            "How can I register for an elective course?",
            "Where can I choose my elective?",
            "How do I add an elective to my student schedule?",
            "Can I select elective courses through the Student Portal?",
            "Where is the option to register for electives?",
            "What steps are required to choose an elective course?"
        ],

        "F22": [
            "How do I change my course section?",
            "Can I drop a course from my timetable?",
            "How can I switch to a different course block?",
            "Where can I submit a course change request?",
            "How do I add or remove a course?",
            "What form is required to change my course registration?"
        ],

        "F23": [
            "How can I pay for a course on held enrolment?",
            "Where do I make a payment for a held course?",
            "How long is my course enrolment held before it expires?",
            "My course registration is on hold, how can I pay?",
            "Where is the payment option for held courses?",
            "What happens if I miss the held course payment deadline?"
        ],

        # Withdrawals and Refunds

        "F24": [
            "How can I withdraw from my college program?",
            "Where do I find the program withdrawal form?",
            "What steps are required to leave my program?",
            "How do I officially discontinue my studies?",
            "Can I submit a program withdrawal request online?",
            "What is the process for withdrawing from college?"
        ],

        # Timetable and Courses

        "F25": [
            "Where can I view my weekly class schedule?",
            "How do I access the timetable calendar?",
            "Where can I check my timetable for a specific week?",
            "How can I navigate between weeks in my timetable?",
            "Where is my Winter 2024 class timetable located?",
            "How do I view changes to my weekly student schedule?"
        ],

        # Additional Student Fees FAQ

        "F26": [
            "Which online services can I use to pay tuition?",
            "Can international students use Flywire to pay college fees?",
            "Does the college accept online banking payments?",
            "How can international students transfer their tuition fees?",
            "Which payment channels are available for college tuition?",
            "Can I use Convera to make a tuition payment?"
        ],

        "F27": [
            "How can I opt into the tuition Payment Schedule?",
            "Is there a payment schedule for returning students?",
            "Can eligible Level 2 students split their tuition payment?",
            "Where can I access the Payment Schedule option?",
            "What are the requirements for joining the tuition Payment Schedule?",
            "Are there additional fees for selecting the Payment Schedule?"
        ],

        "F28": [
            "Why is my tuition payment not showing in the portal?",
            "How long does it take for a fee payment to appear?",
            "Can the college confirm that my tuition payment was received?",
            "I paid my tuition but my balance has not changed.",
            "Why has my recent payment not been posted?",
            "Where can I confirm that my international tuition payment was processed?"
        ],

        "F29": [
            "How can I check the unpaid portion of my Winter 2024 invoice?",
            "Where do I find the amount due for the winter term?",
            "How do I identify my winter semester outstanding fees?",
            "Can I view my Winter 2024 fee balance in the portal?",
            "How can I calculate my winter balance without future charges?",
            "Where can I check how much of my winter invoice remains unpaid?"
        ]
    }

    OUT_OF_SCOPE_QUERIES = [
        "How can I appeal my final grade?",
        "Where can I purchase a campus parking permit?",
        "How do I register for a student club?",
        "What are the campus gym opening hours?",
        "Can I borrow a laptop from the library?",
        "Where can I find off-campus housing?",
        "How do I book a library study room?",
        "Where can I buy my course textbooks?",
        "How can I apply for an on-campus job?",
        "Does the college provide airport transportation?",
        "Where can I find the cafeteria menu?",
        "How do I access the campus swimming pool?",
        "Can I bring a guest to the college gym?",
        "How do I register for a sports team?",
        "What is the weather forecast for tomorrow?",
        "How do I renew my passport?",
        "Can you help me write a resume?",
        "How do I apply for permanent residency?",
        "How do I repair my personal laptop?",
        "Can you recommend a nearby restaurant?",
        "Where can I buy a public transit pass?",
        "How do I apply for a driver's licence?",
        "What courses are offered at another university?",
        "How can I order food for delivery?",
        "Where can I find a local dentist?"
    ]

    def __init__(self):

        self.faq_path = (
            ROOT / "data" / "curated" / "faq_reviewed.csv"
        )

        self.seed_path = (
            ROOT / "data" / "curated" / "intent_seeds.csv"
        )

    def load_faq_data(self):

        if not self.faq_path.exists():

            raise FileNotFoundError(
                f"Reviewed FAQ dataset not found: {self.faq_path}"
            )

        return pd.read_csv(
            self.faq_path,
            dtype=str,
            keep_default_na=False
        )

    def run(self):

        faq_df = self.load_faq_data()

        expected_ids = set(faq_df["faq_id"])

        provided_ids = set(self.SEED_QUERIES)

        if expected_ids != provided_ids:

            raise ValueError(
                "FAQ identifiers do not match the seed queries."
            )

        records = []
        seed_number = 1

        # Generate six queries for each FAQ
        for _, row in faq_df.iterrows():

            faq_id = row["faq_id"]

            queries = self.SEED_QUERIES[faq_id]

            for query in queries:

                records.append({
                    "query": query,
                    "intent": row["intent"],
                    "faq_id": faq_id,
                    "seed_id": f"S{seed_number:04d}",
                    "origin": "llm_assisted",
                    "author": "ChatGPT"
                })

                seed_number += 1

        # Generate out-of-scope queries
        for query in self.OUT_OF_SCOPE_QUERIES:

            records.append({
                "query": query,
                "intent": "out_of_scope",
                "faq_id": "",
                "seed_id": f"S{seed_number:04d}",
                "origin": "llm_assisted",
                "author": "ChatGPT"
            })

            seed_number += 1

        df = pd.DataFrame(records)

        # Validate empty queries
        if df["query"].str.strip().eq("").any():

            raise ValueError(
                "Empty queries detected."
            )

        # Check duplicate seed identifiers
        if df["seed_id"].duplicated().any():

            raise ValueError(
                "Duplicate seed identifiers detected."
            )

        # Check normalized query duplicates
        normalized = df["query"].apply(
            TextPreprocessor.clean_for_tfidf
        )

        if normalized.duplicated().any():

            raise ValueError(
                "Duplicate student queries detected."
            )

        # Validate total record count
        expected_count = (
            len(faq_df) * 6
            + len(self.OUT_OF_SCOPE_QUERIES)
        )

        if len(df) != expected_count:

            raise ValueError(
                "Unexpected seed query count."
            )

        # Protect an already populated seed dataset
        if self.seed_path.exists():

            existing = pd.read_csv(
                self.seed_path,
                dtype=str,
                keep_default_na=False
            )

            if existing["query"].str.strip().ne("").any():

                raise FileExistsError(
                    "The existing seed dataset contains completed "
                    "queries. Back it up before regenerating."
                )

        # Save completed dataset
        self.seed_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        df.to_csv(
            self.seed_path,
            index=False,
            encoding="utf-8"
        )

        print("\nIntent seed dataset generated successfully.")

        print("FAQ records:", len(faq_df))

        print(
            "FAQ-based queries:",
            len(df[df["intent"] != "out_of_scope"])
        )

        print(
            "Out-of-scope queries:",
            len(self.OUT_OF_SCOPE_QUERIES)
        )

        print("Total seed queries:", len(df))

        print("\nIntent distribution:")
        print(df["intent"].value_counts())

        print("\nEmpty queries:", df["query"].eq("").sum())

        print("\nSaved to:", self.seed_path)

        return df


if __name__ == "__main__":

    generator = IntentSeedGenerator()

    generator.run()