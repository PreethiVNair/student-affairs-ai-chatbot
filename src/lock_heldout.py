"""Merge, validate and LOCK the held-out files (Member 4, guide section 6).

  python -m src.lock_heldout --status     what exists / what is still missing
  python -m src.lock_heldout --lock       merge heldout_member{2,3,4}.csv -> heldout_queries.csv, write LOCK.json
  python -m src.lock_heldout --verify     fail if a locked file changed (used by tests and CI)

Locking is refused until: all three member files have 40 reviewed rows (reviewer filled, reviewer != author),
distress_test.csv has 45 reviewed rows, there are no duplicates / near-duplicates, and (if present) no overlap with
data/processed/intent_dataset.csv.  After locking nobody edits these files; evaluate_models records each use in
reports/test_use_log.md.
"""
import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DIR = Path("data/heldout")
LOCK = DIR / "LOCK.json"
# Contributors to the intent held-out dataset
MEMBERS = {
    2: "heldout_member2.csv",
    4: "heldout_member4.csv"
}
MERGED, DISTRESS = "heldout_queries.csv", "distress_test.csv"
OUT_COLS = ["query", "intent", "expected_faq_id", "author", "reviewer"]   # src/evaluate_intent.py requires reviewer
DISTRESS_COLS = ["query", "label", "category", "author", "reviewer"]
INTENTS = {"financial_aid", "timetable_courses", "fees_payments", "withdrawal_refund", "account_portal_privacy",
           "out_of_scope"}
JACCARD = 0.8


def toks(t):
    return set(re.findall(r"[a-z0-9']+", str(t).lower()))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def near_dups(queries):
    out, sets = [], [toks(q) for q in queries]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            u = sets[i] | sets[j]
            if u and len(sets[i] & sets[j]) / len(u) >= JACCARD:
                out.append((queries[i], queries[j]))
    return out


def check_member(path, n_expected, label_col):
    p = []
    if not path.exists():
        return [f"{path.name}: missing"]
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if len(df) != n_expected:
        p.append(f"{path.name}: {len(df)} rows, expected {n_expected}")
    for c in ("query", label_col, "author", "reviewer"):
        if c not in df.columns:
            return p + [f"{path.name}: missing column {c}"]
    if "reviewer" in df.columns:
        if (df["reviewer"].str.strip() == "").any():
            p.append(f"{path.name}: not fully reviewed (reviewer blank)")
        if (df["reviewer"] == df["author"]).any():
            p.append(f"{path.name}: an author reviewed their own rows")
    if label_col == "intent":
        bad = set(df["intent"]) - INTENTS
        if bad:
            p.append(f"{path.name}: unknown intents {sorted(bad)}")
        if ((df["intent"] == "out_of_scope") != (df["expected_faq_id"] == "")).any():
            p.append(f"{path.name}: expected_faq_id must be blank exactly for out_of_scope")
    elif not set(df["label"]) <= {"0", "1"}:
        p.append(f"{path.name}: label must be 0 or 1")
    for a, b in near_dups(list(df["query"])):
        p.append(f"{path.name}: near-duplicate '{a}' ~ '{b}'")
    return p


def status():
    problems = []
    for m, f in MEMBERS.items():
        path = DIR / f
        if path.exists():
            df = pd.read_csv(path, dtype=str, keep_default_na=False)
            rev = int((df.get("reviewer", pd.Series([""] * len(df))).str.strip() != "").sum())
            print(f"{f}: {len(df)} rows, {rev} reviewed")
        else:
            print(f"{f}: MISSING (Member {m})")
    print(f"{DISTRESS}: " + (f"{len(pd.read_csv(DIR / DISTRESS))} rows" if (DIR / DISTRESS).exists() else "MISSING (Member 1)"))
    print("LOCK.json: " + ("present" if LOCK.exists() else "not locked yet"))
    return problems


def lock(force=False):
    if LOCK.exists() and not force:
        sys.exit("already locked; refusing to overwrite (use --force only with team agreement)")
    problems = []
    frames = []
    for m, f in MEMBERS.items():
        problems += check_member(DIR / f, 40, "intent")
        if (DIR / f).exists():
            frames.append(pd.read_csv(DIR / f, dtype=str, keep_default_na=False))
    parts = sorted(DIR.glob("distress_test_member*.csv"))      # 15 messages per author -> distress_test.csv (45)
    if parts and not (DIR / DISTRESS).exists():
        part_problems = []
        for pth in parts:
            part_problems += check_member(pth, 15, "label")
        if part_problems or len(parts) != 3:
            problems += part_problems + ([f"distress: {len(parts)} part file(s), expected 3 x 15 messages"] if len(parts) != 3 else [])
        else:
            pd.concat([pd.read_csv(x, dtype=str, keep_default_na=False) for x in parts], ignore_index=True)[DISTRESS_COLS] \
                .to_csv(DIR / DISTRESS, index=False)
    if (DIR / DISTRESS).exists():
        problems += check_member(DIR / DISTRESS, 45, "label")
    elif not parts:
        problems.append("distress_test.csv: missing (need distress_test_member*.csv, 15 messages each)")
    if not problems and frames:
        merged = pd.concat(frames, ignore_index=True)
        for a, b in near_dups(list(merged["query"])):
            problems.append(f"cross-author near-duplicate '{a}' ~ '{b}'")
        train = Path("data/processed/intent_dataset.csv")
        if train.exists():
            sys.path.insert(0, ".")
            from src.prepare_data import check_leakage
            problems += [str(x) for x in check_leakage(pd.read_csv(train), [str(DIR / f) for f in MEMBERS.values()])]
        else:
            print("note: data/processed/intent_dataset.csv not found, training-leakage check skipped")
    if problems:
        print("NOT LOCKED:")
        [print("  -", x) for x in problems]
        sys.exit(1)
    merged[OUT_COLS].to_csv(DIR / MERGED, index=False)
    files = {MERGED: sha(DIR / MERGED), DISTRESS: sha(DIR / DISTRESS), **{f: sha(DIR / f) for f in MEMBERS.values()}}
    LOCK.write_text(json.dumps({"locked_at": datetime.now(timezone.utc).isoformat(), "files": files}, indent=2))
    print(f"locked {len(merged)} intent queries + distress test; wrote {LOCK}")


def verify():
    if not LOCK.exists():
        print("not locked yet")
        return 0
    changed = [n for n, h in json.loads(LOCK.read_text())["files"].items() if not (DIR / n).exists() or sha(DIR / n) != h]
    print("held-out files modified after lock: " + ", ".join(changed) if changed else "held-out lock intact")
    return 1 if changed else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--status", action="store_true")
    g.add_argument("--lock", action="store_true")
    g.add_argument("--verify", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.status:
        status()
    elif a.lock:
        lock(a.force)
    else:
        sys.exit(verify())
