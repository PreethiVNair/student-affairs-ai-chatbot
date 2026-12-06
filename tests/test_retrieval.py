import pandas as pd
import pytest

from src.faq_retrieval import FAQRetriever
from src.preprocessing import TextPreprocessor


# Create a temporary FAQ dataset for unit testing
@pytest.fixture
def faq_data():

    records = [
        {
            "faq_id": "T01",
            "question": "How do I pay tuition fees?",
            "answer": "Tuition fees can be paid online.",
            "intent": "fees_payments"
        },
        {
            "faq_id": "T02",
            "question": "How do I apply for OSAP?",
            "answer": "Submit an OSAP application.",
            "intent": "financial_aid"
        },
        {
            "faq_id": "T03",
            "question": "How can I access my timetable?",
            "answer": "Access your timetable through the portal.",
            "intent": "timetable_courses"
        },
        {
            "faq_id": "T04",
            "question": "Can I request a payment extension?",
            "answer": "Payment extensions may be available.",
            "intent": "fees_payments",
            "conflict_group": "payment_extension"
        },
        {
            "faq_id": "T05",
            "question": "Are payment extensions allowed?",
            "answer": "Payment extensions are not available.",
            "intent": "fees_payments",
            "conflict_group": "payment_extension"
        }
    ]

    # Add common source metadata
    for record in records:

        record.update({
            "source_file": "synthetic_test.pdf",
            "source_page": "1",
            "source_date": "Winter 2024",
            "source_url": "https://example.com",
            "historical": "True",
            "duplicate_of": ""
        })

        record.setdefault("conflict_group", "")

    return pd.DataFrame(records)


# Initialize retrieval using the temporary dataset
@pytest.fixture
def retriever(tmp_path, faq_data):

    csv_path = tmp_path / "faq_test.csv"

    faq_data.to_csv(csv_path, index=False)

    return FAQRetriever(
        csv_path=csv_path,
        use_answers=False,
        ngram_range=(1, 2)
    )


# Test 1: Normal FAQ retrieval
def test_normal_retrieval(retriever):

    result = retriever.retrieve_faq(
        "How do I pay tuition fees?"
    )

    assert result["faq_id"] == "T01"
    assert result["intent"] == "fees_payments"
    assert result["answer"] != ""


# Test 2: Financial aid retrieval
def test_financial_aid_retrieval(retriever):

    result = retriever.retrieve_faq(
        "How do I apply for OSAP?"
    )

    assert result["faq_id"] == "T02"
    assert result["intent"] == "financial_aid"


# Test 3: Timetable retrieval
def test_timetable_retrieval(retriever):

    result = retriever.retrieve_faq(
        "How can I access my timetable?"
    )

    assert result["faq_id"] == "T03"
    assert result["intent"] == "timetable_courses"


# Test 4: Empty and invalid input
@pytest.mark.parametrize(
    "query",
    ["", "   ", None, 123]
)
def test_empty_input(retriever, query):

    result = retriever.retrieve_faq(query)

    assert result["faq_id"] == ""
    assert result["score"] == 0.0
    assert result["answer"] == ""


# Test 5: Unknown predicted intent
def test_unknown_intent(retriever):

    result = retriever.retrieve_faq(
        "How do I pay tuition fees?",
        intent="unknown_intent"
    )

    assert result["faq_id"] == "T01"


# Test 6: Unsupported query
def test_unsupported_query(retriever):

    result = retriever.retrieve_faq(
        "Astronomy galaxies telescope"
    )

    status = retriever.retrieval_status(result)

    assert status in [
        "no_match",
        "low_similarity"
    ]


# Test 7: Similarity score range
def test_similarity_score_range(retriever):

    result = retriever.retrieve_faq(
        "Tuition fees"
    )

    assert 0.0 <= result["score"] <= 1.0


# Test 8: Top-K retrieval
def test_top_k_retrieval(retriever):

    results = retriever.retrieve_top_k(
        "How do I pay tuition fees?",
        k=3
    )

    assert 1 <= len(results) <= 3
    assert results[0]["faq_id"] == "T01"

    scores = [
        result["score"]
        for result in results
    ]

    assert scores == sorted(
        scores,
        reverse=True
    )


# Test 9: Invalid Top-K value
def test_invalid_top_k(retriever):

    with pytest.raises(ValueError):

        retriever.retrieve_top_k(
            "Tuition fees",
            k=0
        )


# Test 10: Source metadata
def test_source_metadata(retriever):

    result = retriever.retrieve_faq(
        "How do I pay tuition fees?"
    )

    assert result["source"] == "synthetic_test.pdf"
    assert result["page"] == "1"
    assert result["source_date"] == "Winter 2024"
    assert result["source_url"] == "https://example.com"
    assert result["historical"] is True


# Test 11: Conflicting FAQ detection
def test_conflicting_faq(retriever):

    result = retriever.retrieve_faq(
        "Can I request a payment extension?"
    )

    assert result["conflict_group"] == "payment_extension"

    assert (
        retriever.retrieval_status(result)
        == "conflicting_sources"
    )


# Test 12: Retrieve both conflicting entries
def test_conflicting_sources(retriever):

    results = retriever.get_conflicting_faqs(
        "payment_extension"
    )

    assert len(results) == 2

    faq_ids = {
        result["faq_id"]
        for result in results
    }

    assert faq_ids == {"T04", "T05"}


# Test 13: Missing dataset
def test_missing_dataset(tmp_path):

    missing_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):

        FAQRetriever(csv_path=missing_path)


# Test 14: Missing required columns
def test_invalid_dataset(tmp_path):

    invalid_path = tmp_path / "invalid.csv"

    pd.DataFrame({
        "question": ["Test question"]
    }).to_csv(
        invalid_path,
        index=False
    )

    with pytest.raises(ValueError):

        FAQRetriever(csv_path=invalid_path)


# Test 15: Duplicate FAQ identifiers
def test_duplicate_faq_ids(tmp_path, faq_data):

    faq_data.loc[1, "faq_id"] = "T01"

    csv_path = tmp_path / "duplicate.csv"

    faq_data.to_csv(csv_path, index=False)

    with pytest.raises(ValueError):

        FAQRetriever(csv_path=csv_path)


# Test 16: TF-IDF preprocessing
def test_tfidf_preprocessing():

    result = TextPreprocessor.clean_for_tfidf(
        "  HOW   Do I Pay Tuition?  "
    )

    assert result == "how do i pay tuition?"


# Test 17: Negation preservation
def test_negation_preservation():

    result = TextPreprocessor.clean_for_tfidf(
        "I do NOT need financial aid"
    )

    assert "not" in result.split()


# Test 18: Transformer preprocessing
def test_transformer_preprocessing():

    result = TextPreprocessor.clean_for_transformer(
        "  How   Do I Pay Tuition?  "
    )

    assert result == "How Do I Pay Tuition?"