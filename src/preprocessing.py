import re
import unicodedata


class TextPreprocessor:
    """
    Provides separate text preprocessing methods
    for TF-IDF and transformer-based models.
    """

    @staticmethod
    def normalize_whitespace(text):
        """
        Remove unnecessary spaces and normalize
        Unicode characters.
        """

        if text is None:
            return ""

        text = unicodedata.normalize(
            "NFKC", str(text)
        )

        text = re.sub(r"\s+", " ", text)

        return text.strip()

    @classmethod
    def clean_for_tfidf(cls, text):
        """
        Normalize text for TF-IDF vectorization.

        Negation words are preserved.
        """

        text = cls.normalize_whitespace(text)

        text = text.lower()

        return text

    @classmethod
    def clean_for_transformer(cls, text):
        """
        Apply minimal preprocessing for
        transformer-based models.

        Capitalization, punctuation, and negation
        are preserved.
        """

        return cls.normalize_whitespace(text)