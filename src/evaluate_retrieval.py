from pathlib import Path
import json

import numpy as np
import pandas as pd
import yaml

from src.faq_retrieval import FAQRetriever
from src.preprocessing import TextPreprocessor
from src.prepare_data import IntentDatasetBuilder


ROOT = Path(__file__).resolve().parents[1]


class RetrievalEvaluator:
    """
    Evaluates FAQ retrieval using an independent
    held-out intent dataset.
    """

    VALID_INTENTS = {
        "financial_aid",
        "fees_payments",
        "timetable_courses",
        "withdrawal_refund",
        "account_portal_privacy",
        "out_of_scope"
    }

    # Only confirmed equivalent FAQ entries
    EQUIVALENT_FAQS = {
        "F15": {"F15", "F26"},
        "F26": {"F15", "F26"},
        "F17": {"F17", "F29"},
        "F29": {"F17", "F29"}
    }

    def __init__(self):

        self.heldout_path = (
            ROOT / "data" / "heldout"
            / "heldout_queries.csv"
        )

        self.development_path = (
            ROOT / "data" / "processed"
            / "intent_dataset.csv"
        )

        self.reports_dir = ROOT / "reports"

        self.reports_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # Load retrieval configuration
        with open(
            ROOT / "params.yaml",
            encoding="utf-8"
        ) as file:

            params = yaml.safe_load(file)

        self.config = params["retrieval"]

        self.faq_min = float(
            self.config["faq_min"]
        )

        self.faq_high = float(
            self.config["faq_high"]
        )

        self.retriever = FAQRetriever()

    def load_dataset(self):
        """
        Load the independent held-out dataset.
        """

        if not self.heldout_path.exists():

            raise FileNotFoundError(
                "Independent held-out dataset not found. "
                "Obtain heldout_queries.csv from Member 4."
            )

        return pd.read_csv(
            self.heldout_path,
            dtype=str,
            keep_default_na=False
        )

    def validate_dataset(self, df):
        """
        Validate the held-out dataset schema,
        labels, FAQ identifiers and review information.
        """

        required_columns = {
            "query",
            "intent",
            "expected_faq_id",
            "author",
            "reviewer"
        }

        missing_columns = (
            required_columns - set(df.columns)
        )

        if missing_columns:

            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        if df.empty:

            raise ValueError(
                "Held-out dataset is empty."
            )

        if len(df) != 120:

            raise ValueError(
                "Expected 120 independently "
                "authored held-out queries."
            )

        for column in required_columns:

            df[column] = (
                df[column].str.strip()
            )

        essential_columns = [
            "query",
            "intent",
            "author",
            "reviewer"
        ]

        for column in essential_columns:

            if df[column].eq("").any():

                raise ValueError(
                    f"Empty values found in {column}."
                )

        # Ensure independent review metadata
        same_author_reviewer = (
            df["author"].str.casefold()
            == df["reviewer"].str.casefold()
        )

        if same_author_reviewer.any():

            raise ValueError(
                "An author cannot review their own test query."
            )

        # Validate intent categories
        invalid_intents = (
            set(df["intent"])
            - self.VALID_INTENTS
        )

        if invalid_intents:

            raise ValueError(
                f"Invalid intent labels: {invalid_intents}"
            )

        missing_intents = (
            self.VALID_INTENTS
            - set(df["intent"])
        )

        if missing_intents:

            raise ValueError(
                f"Missing intent categories: {missing_intents}"
            )

        # Validate normalized duplicates
        normalized = df["query"].apply(
            IntentDatasetBuilder.normalize_for_duplicates
        )

        if normalized.eq("").any():

            raise ValueError(
                "A test query contains no usable text."
            )

        if normalized.duplicated().any():

            raise ValueError(
                "Duplicate held-out queries detected."
            )

        # Validate FAQ identifiers
        faq_labels = (
            self.retriever.df
            .set_index("faq_id")["intent"]
            .to_dict()
        )

        for row in df.itertuples(index=False):

            if row.intent == "out_of_scope":

                if row.expected_faq_id != "":

                    raise ValueError(
                        "Out-of-scope queries must "
                        "have blank FAQ identifiers."
                    )

            elif (
                faq_labels.get(row.expected_faq_id)
                != row.intent
            ):

                raise ValueError(
                    "Expected FAQ ID does not match "
                    "its assigned intent."
                )

        self.check_development_overlap(
            normalized
        )

        print(
            "Held-out structural validation passed."
        )

    def check_development_overlap(
        self,
        normalized_test_queries
    ):
        """
        Check normalized exact overlap between
        development and held-out queries.
        """

        if not self.development_path.exists():

            raise FileNotFoundError(
                "Development dataset unavailable "
                "for overlap checking."
            )

        development_df = pd.read_csv(
            self.development_path,
            dtype=str,
            keep_default_na=False
        )

        normalized_development = (
            development_df["query"].apply(
                IntentDatasetBuilder
                .normalize_for_duplicates
            )
        )

        overlap = (
            set(normalized_test_queries)
            & set(normalized_development)
        )

        if overlap:

            raise ValueError(
                f"Detected {len(overlap)} overlapping "
                "development and held-out queries. "
                "Refer these records to Member 4."
            )

        print(
            "No normalized exact overlap detected "
            "between development and held-out queries."
        )

    def get_equivalent_ids(self, faq_id):
        """
        Return confirmed equivalent FAQ identifiers.
        """

        return self.EQUIVALENT_FAQS.get(
            faq_id,
            {faq_id}
        )

    def evaluate_queries(self, dataset):
        """
        Perform Top-1 and Top-3 FAQ retrieval,
        and classify retrieval outcomes.
        """

        records = []

        for row in dataset.itertuples(index=False):

            matches = (
                self.retriever.retrieve_top_k(
                    row.query,
                    k=3
                )
            )

            best = (
                matches[0]
                if matches
                else self.retriever.empty_result()
            )

            retrieved_ids = [
                match["faq_id"]
                for match in matches
            ]

            supported = (
                row.intent != "out_of_scope"
            )

            acceptable_ids = (
                self.get_equivalent_ids(
                    row.expected_faq_id
                )
                if supported
                else set()
            )

            accepted = (
                bool(best["faq_id"])
                and best["score"] >= self.faq_min
            )

            exact_top1 = (
                supported
                and best["faq_id"]
                == row.expected_faq_id
            )

            exact_top3 = (
                supported
                and row.expected_faq_id
                in retrieved_ids
            )

            equivalent_top1 = (
                supported
                and best["faq_id"]
                in acceptable_ids
            )

            equivalent_top3 = (
                supported
                and any(
                    faq_id in acceptable_ids
                    for faq_id in retrieved_ids
                )
            )

            intent_mismatch = (
                supported
                and bool(best["faq_id"])
                and best["intent"] != row.intent
            )

            if supported:

                if not accepted:

                    outcome = "False Rejection"

                elif equivalent_top1:

                    outcome = "Correct Acceptance"

                else:

                    outcome = "Incorrect Acceptance"

            else:

                if accepted:

                    outcome = "False Acceptance"

                else:

                    outcome = "Correct Rejection"

            records.append({

                "query": row.query,

                "expected_intent": row.intent,

                "expected_faq_id":
                    row.expected_faq_id,

                "retrieved_faq_id":
                    best["faq_id"],

                "retrieved_intent":
                    best["intent"],

                "retrieved_top3":
                    "|".join(retrieved_ids),

                "score": float(best["score"]),

                "supported": bool(supported),

                "accepted": bool(accepted),

                "exact_top1": bool(exact_top1),

                "exact_top3": bool(exact_top3),

                "equivalent_top1":
                    bool(equivalent_top1),

                "equivalent_top3":
                    bool(equivalent_top3),

                "intent_mismatch":
                    bool(intent_mismatch),

                "conflict_group":
                    best["conflict_group"],

                "outcome": outcome,

                "source": best["source"],

                "source_page": best["page"]
            })

        return pd.DataFrame(records)

    @staticmethod
    def safe_mean(series):
        """
        Calculate a mean while handling empty groups.
        """

        if len(series) == 0:

            return None

        return float(series.mean())

    def calculate_metrics(self, results):
        """
        Calculate independent retrieval metrics.
        """

        supported = results[
            results["supported"]
        ]

        unsupported = results[
            ~results["supported"]
        ]

        accepted = results[
            results["accepted"]
        ]

        correct_acceptance = (
            supported["accepted"]
            & supported["equivalent_top1"]
        )

        metrics = {

            "evaluation_type":
                "independent_heldout",

            "component":
                "faq_retrieval_only",

            "total_queries":
                int(len(results)),

            "supported_queries":
                int(len(supported)),

            "out_of_scope_queries":
                int(len(unsupported)),

            "faq_min":
                self.faq_min,

            "faq_high":
                self.faq_high,

            "use_answers":
                self.config["use_answers"],

            "ngram_range":
                list(self.config["ngram_range"]),

            "stop_words":
                self.config.get("stop_words"),

            "exact_top1":
                self.safe_mean(
                    supported["exact_top1"]
                ),

            "exact_top3":
                self.safe_mean(
                    supported["exact_top3"]
                ),

            "equivalent_top1":
                self.safe_mean(
                    supported["equivalent_top1"]
                ),

            "equivalent_top3":
                self.safe_mean(
                    supported["equivalent_top3"]
                ),

            "supported_acceptance":
                self.safe_mean(
                    supported["accepted"]
                ),

            "out_of_scope_rejection":
                self.safe_mean(
                    ~unsupported["accepted"]
                ),

            "correct_acceptance_rate":
                self.safe_mean(
                    correct_acceptance
                ),

            "accepted_precision":
                self.safe_mean(
                    accepted["equivalent_top1"]
                ),

            "intent_mismatches":
                int(
                    results["intent_mismatch"].sum()
                ),

            "conflict_matches":
                int(
                    results["conflict_group"]
                    .ne("")
                    .sum()
                ),

            "outcome_counts": {
                outcome: int(count)

                for outcome, count in (
                    results["outcome"]
                    .value_counts()
                    .items()
                )
            }
        }

        return metrics

    def calculate_intent_metrics(
        self,
        results
    ):
        """
        Calculate retrieval performance
        for each supported intent category.
        """

        supported = results[
            results["supported"]
        ].copy()

        supported["correct_accepted"] = (
            supported["accepted"]
            & supported["equivalent_top1"]
        )

        return (
            supported.groupby(
                "expected_intent"
            ).agg(

                query_count=("query", "size"),

                exact_top1=("exact_top1", "mean"),

                exact_top3=("exact_top3", "mean"),

                equivalent_top1=(
                    "equivalent_top1",
                    "mean"
                ),

                equivalent_top3=(
                    "equivalent_top3",
                    "mean"
                ),

                acceptance_rate=(
                    "accepted",
                    "mean"
                ),

                correct_acceptance_rate=(
                    "correct_accepted",
                    "mean"
                ),

                mean_similarity=(
                    "score",
                    "mean"
                )

            ).reset_index()
        )

    def save_reports(
        self,
        results,
        metrics,
        intent_metrics
    ):
        """
        Save evaluation results for reproducibility
        and project reporting.
        """

        metrics_path = (
            self.reports_dir
            / "retrieval_metrics.json"
        )

        with open(
            metrics_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metrics,
                file,
                indent=4,
                allow_nan=False
            )

        results.to_csv(
            self.reports_dir
            / "retrieval_results.csv",
            index=False
        )

        intent_metrics.to_csv(
            self.reports_dir
            / "retrieval_intent_metrics.csv",
            index=False
        )

        errors = results[
            results["outcome"].isin([

                "Incorrect Acceptance",

                "False Rejection",

                "False Acceptance"
            ])
        ]

        errors.to_csv(
            self.reports_dir
            / "retrieval_errors.csv",
            index=False
        )

        print(
            "Independent retrieval reports saved."
        )

    def run(self):
        """
        Execute the independent evaluation pipeline.
        """

        dataset = self.load_dataset()

        self.validate_dataset(dataset)

        results = self.evaluate_queries(
            dataset
        )

        metrics = self.calculate_metrics(
            results
        )

        intent_metrics = (
            self.calculate_intent_metrics(
                results
            )
        )

        self.save_reports(
            results,
            metrics,
            intent_metrics
        )

        print("\nIndependent Retrieval Metrics:")

        print(
            json.dumps(
                metrics,
                indent=4
            )
        )

        return results, metrics, intent_metrics


if __name__ == "__main__":

    evaluator = RetrievalEvaluator()

    evaluator.run()