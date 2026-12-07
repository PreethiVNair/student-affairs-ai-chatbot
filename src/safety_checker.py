
import yaml
import re
from pathlib import Path


# Locate the project configuration file
PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = PROJECT_ROOT / "configs" / "safety_rules.yaml"


# Load safety rules from YAML
def load_safety_rules():

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        rules = yaml.safe_load(file)

    return rules


# Check whether a phrase is negated
def is_negated(message, phrase, negation_words):

    message = message.lower()
    phrase = phrase.lower()

    position = message.find(phrase)

    if position == -1:
        return False

    # Get the three words before the matched phrase
    preceding_text = message[:position]
    preceding_words = preceding_text.split()[-3:]

    return any(
        word in negation_words
        for word in preceding_words
    )


# Check a student message against safety rules
def check_safety(message):

    if not message or not message.strip():
        return {
            "flagged": True,
            "category": "empty_input",
            "matched_phrase": None
        }

    rules = load_safety_rules()
    message = message.lower()

    # 1. Check explicit human requests
    for phrase in rules["human_request_phrases"]:

        if phrase.lower() in message:
            return {
                "flagged": True,
                "category": "human_request",
                "matched_phrase": phrase
            }

    # 2. Check high-risk phrases
    # Negation must never suppress these rules
    for phrase in rules["high_risk_phrases"]:

        if phrase.lower() in message:
            return {
                "flagged": True,
                "category": "high_risk",
                "matched_phrase": phrase
            }

    # 3. Check low-risk emotional phrases
    for phrase in rules["low_risk_phrases"]:

        if phrase.lower() in message:

            if is_negated(
                message,
                phrase,
                rules["negation_words"]
            ):
                continue

            return {
                "flagged": True,
                "category": "low_risk",
                "matched_phrase": phrase
            }

    # 4. No safety phrase detected
    return {
        "flagged": False,
        "category": "none",
        "matched_phrase": None
    }
