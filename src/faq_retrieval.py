from pathlib import Path

import pandas as pd
import numpy as np
import yaml

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing import TextPreprocessor


ROOT = Path(__file__).resolve().parents[1]
_USE_CONFIG = object()


class FAQRetriever:
    """
    Retrieves relevant FAQ entries using TF-IDF
    vectorization and cosine similarity.
    """

    def __init__(
        self,
        csv_path=None,
        use_answers=None,
        stop_words=None,
        ngram_range=None
    ):

        # Configure dataset path
        if csv_path is None:
            csv_path = (
                ROOT / "data" / "curated"
                / "faq_reviewed.csv"
            )

        self.csv_path = Path(csv_path)

        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"FAQ dataset not found: {self.csv_path}"
            )

        # Load FAQ dataset
        self.df = pd.read_csv(
            self.csv_path,
            dtype=str,
            keep_default_na=False
        )

        self.validate_data()

        # Load configuration
        with open(
            ROOT / "params.yaml",
            encoding="utf-8"
        ) as file:

            params = yaml.safe_load(file)

        config = params["retrieval"]

        self.use_answers = (
            config["use_answers"]
            if use_answers is None
            else use_answers
        )

        self.ngram_range = (
            tuple(config["ngram_range"])
            if ngram_range is None
            else tuple(ngram_range)
        )

        self.stop_words = (
            config.get("stop_words")
            if stop_words is None
            else stop_words
        )

        self.faq_min = float(config["faq_min"])

        self.faq_high = float(config["faq_high"])

        if not 0 <= self.faq_min <= self.faq_high <= 1:

            raise ValueError(
                "Retrieval thresholds must satisfy "
                "0 <= faq_min <= faq_high <= 1."
            )

        # Prepare FAQ documents
        self.documents = self.prepare_documents()

        # Initialize TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            ngram_range=self.ngram_range,
            stop_words=self.stop_words
        )

        # Fit the vectorizer once
        self.faq_vectors = (
            self.vectorizer.fit_transform(
                self.documents
            )
        )

    def validate_data(self):
        """
        Validate essential FAQ dataset features.
        """

        required_columns = {
            "faq_id",
            "question",
            "answer",
            "intent",
            "source_file",
            "source_page",
            "source_date",
            "source_url",
            "historical",
            "conflict_group",
            "duplicate_of"
        }

        missing = (
            required_columns - set(self.df.columns)
        )

        if missing:

            raise ValueError(
                f"Missing FAQ columns: {missing}"
            )

        if self.df.empty:

            raise ValueError(
                "FAQ dataset is empty."
            )

        if self.df["faq_id"].duplicated().any():

            raise ValueError(
                "Duplicate FAQ identifiers detected."
            )

        essential = [
            "faq_id",
            "question",
            "answer",
            "intent",
            "source_file",
            "source_page",
            "source_date"
        ]

        for column in essential:

            if self.df[column].str.strip().eq("").any():

                raise ValueError(
                    f"Empty values in {column}"
                )

    def prepare_documents(self):
        """
        Prepare FAQ documents for vectorization.
        """

        if self.use_answers:

            documents = (
                self.df["question"]
                + " "
                + self.df["answer"]
            )

        else:

            documents = self.df["question"]

        return documents.apply(
            TextPreprocessor.clean_for_tfidf
        )

    @staticmethod
    def empty_result():
        """
        Return a consistent result when no
        matching FAQ is available.
        """

        return {
            "faq_id": "",
            "question": "",
            "answer": "",
            "score": 0.0,
            "intent": "",
            "source": "",
            "page": "",
            "source_date": "",
            "source_url": "",
            "historical": True,
            "conflict_group": "",
            "duplicate_of": ""
        }

    def format_result(self, index, score):
        """
        Convert a matched FAQ into the agreed
        chatbot response format.
        """

        row = self.df.iloc[index]

        return {
            "faq_id": row["faq_id"],
            "question": row["question"],
            "answer": row["answer"],
            "score": float(
                np.clip(score, 0.0, 1.0)
            ),
            "intent": row["intent"],
            "source": row["source_file"],
            "page": row["source_page"],
            "source_date": row["source_date"],
            "source_url": row["source_url"],
            "historical": (
                str(row["historical"])
                .strip()
                .lower() == "true"
            ),
            "conflict_group": row["conflict_group"],
            "duplicate_of": row["duplicate_of"]
        }

    def calculate_similarity(self, question):
        """
        Calculate cosine similarity between
        a student query and all FAQ documents.
        """

        if not isinstance(question, str):

            return np.zeros(len(self.df))

        query = (
            TextPreprocessor.clean_for_tfidf(
                question
            )
        )

        if not query:

            return np.zeros(len(self.df))

        query_vector = self.vectorizer.transform(
            [query]
        )

        scores = cosine_similarity(
            query_vector,
            self.faq_vectors
        ).flatten()

        return np.clip(scores, 0.0, 1.0)

    def retrieve_top_k(self, question, k=3):
        """
        Return the top-k relevant FAQ entries
        sorted by cosine similarity.
        """

        if not isinstance(k, int) or k <= 0:

            raise ValueError(
                "k must be a positive integer."
            )

        scores = self.calculate_similarity(
            question
        )

        if not np.any(scores > 0):

            return []

        indices = np.argsort(
            -scores,
            kind="stable"
        )[:k]

        results = []

        for index in indices:

            if scores[index] <= 0:
                continue

            results.append(
                self.format_result(
                    index,
                    scores[index]
                )
            )

        return results

    def retrieve_faq(self, question, intent=None):
        """
        Return the most relevant FAQ.

        Retrieval searches the entire knowledge base
        rather than filtering by predicted intent.
        """

        results = self.retrieve_top_k(
            question,
            k=1
        )

        if not results:

            return self.empty_result()

        return results[0]

    def get_conflicting_faqs(self, conflict_group):
        """
        Retrieve all source entries belonging
        to the same conflict group.
        """

        if not conflict_group:

            return []

        matches = self.df[
            self.df["conflict_group"]
            == conflict_group
        ]

        results = []

        for _, row in matches.iterrows():

            results.append({
                "faq_id": row["faq_id"],
                "answer": row["answer"],
                "source": row["source_file"],
                "page": row["source_page"],
                "source_date": row["source_date"],
                "historical": (
                    row["historical"].strip().lower()
                    == "true"
                )
            })

        return results

    def retrieval_status(self, result):
        """
        Assess the retrieval result using
        the configured similarity thresholds.

        This is a retrieval-only assessment.
        Final escalation is handled by the
        integrated chatbot.
        """

        if not result["faq_id"]:

            return "no_match"

        if result["score"] < self.faq_min:

            return "low_similarity"

        if result["conflict_group"]:

            return "conflicting_sources"

        if result["score"] >= self.faq_high:

            return "high_similarity"

        return "acceptable_similarity"


# Initialize the retriever only when required
_retriever = None


def retrieve_faq(question, intent=None):

    global _retriever

    if _retriever is None:

        _retriever = FAQRetriever()

    return _retriever.retrieve_faq(
        question,
        intent
    )