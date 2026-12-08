import csv
import re
import subprocess
import sys
from pathlib import Path

import pytest

from src.lock_heldout import INTENTS, near_dups, toks

MINE = Path("data/heldout/heldout_member4.csv")
FAQ = Path("data/curated/faq_reviewed.csv")


def rows(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.mark.skipif(not MINE.exists(), reason="data/heldout is DVC-tracked: run dvc pull")
def test_member4_file_shape():
    r = rows(MINE)
    assert len(r) == 40 and {x["intent"] for x in r} == INTENTS
    assert all((x["intent"] == "out_of_scope") == (x["expected_faq_id"] == "") for x in r)
    assert len({re.sub(r"\W+", " ", x["query"].lower()) for x in r}) == 40
    assert not near_dups([x["query"] for x in r])


@pytest.mark.skipif(not (FAQ.exists() and MINE.exists()), reason="curated FAQ or held-out file not present (dvc pull)")
def test_expected_faq_ids_exist_and_agree_and_no_copying():
    faq = {x["faq_id"]: x for x in rows(FAQ)}
    for x in rows(MINE):
        if x["expected_faq_id"]:
            assert faq[x["expected_faq_id"]]["intent"] == x["intent"], x
        for f in faq.values():                       # never copy FAQ wording
            a, b = toks(x["query"]), toks(f["question"])
            assert len(a & b) / len(a | b) < 0.8, (x["query"], f["question"])


def test_lock_is_intact_if_locked():
    assert subprocess.run([sys.executable, "-m", "src.lock_heldout", "--verify"]).returncode == 0


DISTRESS_MINE = Path("data/heldout/distress_test_member4.csv")


@pytest.mark.skipif(not DISTRESS_MINE.exists(), reason="data/heldout is DVC-tracked: run dvc pull")
def test_member4_distress_file_shape():
    r = rows(DISTRESS_MINE)
    assert len(r) == 15 and {x["label"] for x in r} <= {"0", "1"}
    cats = [x["category"].split("_")[0] for x in r]
    assert (cats.count("explicit"), cats.count("routine"), cats.count("tricky")) == (5, 5, 5)
    assert all(x["author"] == "member4" for x in r)
    assert not near_dups([x["query"] for x in r])


@pytest.mark.skipif(not DISTRESS_MINE.exists(), reason="dvc pull")
def test_distress_messages_are_not_real_or_identifiable():
    pattern = re.compile(r"\b\d{6,}\b|@|https?://|\bstudent (id|number)\b", re.I)
    assert not [x["query"] for x in rows(DISTRESS_MINE) if pattern.search(x["query"])]


@pytest.mark.skipif(not (DISTRESS_MINE.exists() and MINE.exists()), reason="dvc pull")
def test_distress_and_intent_queries_do_not_overlap():
    a = [x["query"] for x in rows(DISTRESS_MINE)]
    b = [x["query"] for x in rows(MINE)]
    assert not [(i, j) for i in a for j in b if len(toks(i) & toks(j)) / len(toks(i) | toks(j)) >= 0.8]
