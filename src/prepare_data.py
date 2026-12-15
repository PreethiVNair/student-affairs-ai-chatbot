from pathlib import Path
import random
import re

import pandas as pd
import yaml

from src.preprocessing import TextPreprocessor


ROOT = Path(__file__).resolve().parents[1]


class IntentDatasetBuilder:
    """
    Builds a labelled intent classification dataset
    from reviewed FAQs and original seed queries.
    """

    VALID_INTENTS = {
        "financial_aid",
        "fees_payments",
        "timetable_courses",
        "withdrawal_refund",
        "account_portal_privacy",
        "out_of_scope"
    }

    VALID_ORIGINS = {
        "hand",
        "llm_assisted"
    }

    def __init__(self):

        self.curated_dir = ROOT / "data" / "curated"
        self.output_dir = ROOT / "data" / "processed"

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # Load configuration parameters
        with open(
            ROOT / "params.yaml",
            encoding="utf-8"
        ) as file:

            params = yaml.safe_load(file)

        self.seed = params["seed"]

        self.random = random.Random(self.seed)

        self.n_variants = params[
            "prepare"
        ]["n_variants_per_seed"]

    @staticmethod
    def normalize_for_duplicates(text):
        """
        Normalize case, whitespace, and punctuation
        for duplicate detection.
        """

        text = TextPreprocessor.clean_for_tfidf(text)

        text = re.sub(r"[^\w\s]", "", text)

        return " ".join(text.split())

    def load_data(self):
        """
        Load the reviewed FAQ and seed datasets.
        """

        faq_path = (
            self.curated_dir / "faq_reviewed.csv"
        )

        seed_path = (
            self.curated_dir / "intent_seeds.csv"
        )

        if not faq_path.exists():

            raise FileNotFoundError(
                f"Reviewed FAQ file missing: {faq_path}"
            )

        if not seed_path.exists():

            raise FileNotFoundError(
                f"Intent seed file missing: {seed_path}"
            )

        faq = pd.read_csv(
            faq_path,
            dtype=str,
            keep_default_na=False
        )

        seeds = pd.read_csv(
            seed_path,
            dtype=str,
            keep_default_na=False
        )

        return faq, seeds

    def validate_seeds(self, faq, seeds):
        """
        Validate columns, intent labels, FAQ IDs,
        data origins, and original seed queries.
        """

        required_columns = {
            "query",
            "intent",
            "faq_id",
            "seed_id",
            "origin",
            "author"
        }

        missing_columns = (
            required_columns - set(seeds.columns)
        )

        if missing_columns:

            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        if seeds.empty:

            raise ValueError(
                "Intent seed dataset is empty."
            )

        # Remove unnecessary whitespace
        for column in required_columns:

            seeds[column] = seeds[column].str.strip()

        essential_columns = [
            "query",
            "intent",
            "seed_id",
            "origin",
            "author"
        ]

        for column in essential_columns:

            if seeds[column].eq("").any():

                raise ValueError(
                    f"Empty values found in {column}."
                )

        if seeds["seed_id"].duplicated().any():

            raise ValueError(
                "Duplicate seed identifiers detected."
            )

        invalid_intents = (
            set(seeds["intent"]) - self.VALID_INTENTS
        )

        if invalid_intents:

            raise ValueError(
                f"Invalid intent labels: {invalid_intents}"
            )

        missing_intents = (
            self.VALID_INTENTS - set(seeds["intent"])
        )

        if missing_intents:

            raise ValueError(
                f"Missing intent categories: {missing_intents}"
            )

        invalid_origins = (
            set(seeds["origin"]) - self.VALID_ORIGINS
        )

        if invalid_origins:

            raise ValueError(
                f"Invalid data origins: {invalid_origins}"
            )

        if faq["faq_id"].duplicated().any():

            raise ValueError(
                "Duplicate FAQ identifiers detected."
            )

        faq_labels = faq.set_index(
            "faq_id"
        )["intent"].to_dict()

        for _, row in seeds.iterrows():

            if row["intent"] == "out_of_scope":

                if row["faq_id"] != "":

                    raise ValueError(
                        "Out-of-scope FAQ ID must be blank."
                    )

            elif (
                faq_labels.get(row["faq_id"])
                != row["intent"]
            ):

                raise ValueError(
                    f"Incorrect FAQ label: {row['seed_id']}"
                )

        # Identify duplicate seeds across different groups
        normalized = seeds["query"].apply(
            self.normalize_for_duplicates
        )

        if normalized.eq("").any():

            raise ValueError(
                "A seed contains no usable text."
            )

        repeated = seeds[
            normalized.duplicated(keep=False)
        ]

        if not repeated.empty:

            duplicate_ids = repeated[
                "seed_id"
            ].tolist()

            raise ValueError(
                "Duplicate normalized seed queries found. "
                f"Review these seed IDs: {duplicate_ids}"
            )

        print("Seed dataset validation successful.")

    def create_typo(self, text):
        """
        Generate a spelling variation by swapping
        two adjacent characters.
        """

        words = text.split()

        candidates = [
            index
            for index, word in enumerate(words)
            if len(word) >= 5 and word.isalpha()
        ]

        if not candidates:
            return text

        index = self.random.choice(candidates)

        word = words[index]

        position = self.random.randint(
            1, len(word) - 2
        )

        words[index] = (
            word[:position]
            + word[position + 1]
            + word[position]
            + word[position + 2:]
        )

        return " ".join(words)

    def generate_variants(self, query):
        """
        Generate controlled query variations while
        preserving the original intent.
        """

        variants = [
            query.lower(),
            self.create_typo(query),
            query.rstrip("?!.,")
        ]

        # Remove identical variations
        variants = list(
            dict.fromkeys(variants)
        )

        variants = [
            variant
            for variant in variants
            if variant and variant != query
        ]

        self.random.shuffle(variants)

        return variants

    def run(self):
        """
        Validate, augment and save the final
        intent classification dataset.
        """

        # Reset random generator for reproducibility
        self.random.seed(self.seed)

        faq, seeds = self.load_data()

        self.validate_seeds(faq, seeds)

        records = []

        # Reserve all original seed queries before
        # generating any augmented records
        normalized_owners = {
            self.normalize_for_duplicates(row["query"]):
                row["seed_id"]
            for _, row in seeds.iterrows()
        }

        for _, row in seeds.iterrows():

            query = (
                TextPreprocessor.clean_for_transformer(
                    row["query"]
                )
            )

            record = {
                "query": query,
                "intent": row["intent"],
                "faq_id": row["faq_id"],
                "seed_id": row["seed_id"],
                "origin": row["origin"],
                "author": row["author"]
            }

            records.append(record)

            added_variants = 0

            # Generate augmented queries
            for variant in self.generate_variants(query):

                if added_variants >= self.n_variants:
                    break

                normalized = (
                    self.normalize_for_duplicates(variant)
                )

                if not normalized:
                    continue

                owner = normalized_owners.get(normalized)

                # Prevent normalized duplicate queries
                # across different seed groups
                if owner is not None and owner != row["seed_id"]:
                    continue

                normalized_owners[normalized] = row["seed_id"]

                records.append({
                    **record,
                    "query": variant,
                    "origin": "noise"
                })

                added_variants += 1

        df = pd.DataFrame(records)

        df = df.drop_duplicates(
            subset=["query", "intent"]
        )

        # Validate that identical normalized queries
        # cannot belong to different seed groups
        df["normalized"] = df["query"].apply(
            self.normalize_for_duplicates
        )

        group_counts = df.groupby(
            "normalized"
        )["seed_id"].nunique()

        if (group_counts > 1).any():

            raise ValueError(
                "Cross-seed duplicate queries detected."
            )

        df = df.drop(columns=["normalized"])

        # Shuffle the final dataset reproducibly
        df = df.sample(
            frac=1,
            random_state=self.seed
        ).reset_index(drop=True)

        output_path = (
            self.output_dir / "intent_dataset.csv"
        )

        df.to_csv(
            output_path,
            index=False
        )

        print("\nIntent dataset created successfully.")
        print("Original seeds:", len(seeds))
        print("Total training queries:", len(df))

        print("\nIntent distribution:")
        print(df["intent"].value_counts())

        print("\nData origin distribution:")
        print(df["origin"].value_counts())

        print("\nSaved to:", output_path)

        return df
    
def check_leakage(train_df, heldout_paths):
    """
    Detect exact and near-duplicate queries between
    training and held-out datasets using Jaccard similarity.
    """
    problems = []

    def tokenize(text):
        return set(re.findall(r"[a-z0-9']+", str(text).lower()))

    training_queries = [
        (query, tokenize(query))
        for query in train_df["query"]
    ]

    for path in heldout_paths:
        heldout_df = pd.read_csv(
            path,
            dtype=str,
            keep_default_na=False
        )

        for query in heldout_df["query"]:
            query_tokens = tokenize(query)

            for train_query, train_tokens in training_queries:
                union = query_tokens | train_tokens

                if not union:
                    continue

                similarity = (
                    len(query_tokens & train_tokens)
                    / len(union)
                )

                if similarity >= 0.8:
                    problems.append(
                        f"{Path(path).name}: "
                        f"training overlap '{query}' ~ "
                        f"'{train_query}' "
                        f"(similarity={similarity:.2f})"
                    )

    return problems


if __name__ == "__main__":

    builder = IntentDatasetBuilder()

    builder.run()