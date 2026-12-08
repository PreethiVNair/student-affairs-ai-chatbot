import csv
from pathlib import Path

import fitz  # PyMuPDF


ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = ROOT / "data" / "interim" / "faq_candidates.csv"
REGISTRAR_PDF = ROOT / "data" / "raw" / "RO_FAQ_Winter_2024.pdf"
OUTPUT_CSV = ROOT / "data" / "curated" / "faq_reviewed.csv"

PAGE_FIVE_IDS = ("F20", "F21", "F22", "F23", "F24")

LINK_MARKERS = {
    "F01": "/osap/osap-eligibility",
    "F02": "/osap/osap-eligibility",
    "F03": "/page/how-apply-osap",
    "F05": "csnpe-nslsc.canada.ca",
    "F09": "/admissions/tuitionfee/payment.jsp",
    "F10": "/osap/osap-release",
    "F11": "/awards/generalapplication",
    "F12": "consent-for-release-of-personal-information.pdf",
    "F13": "it.conestogac.on.ca/support/student",
    "F24": "/refunds-withdrawals",
}


class FaqReviewer:
    def restore_page_five(self, document, rows_by_id):
        page = document[4]  # PDF page 5 uses index 4.

        # Select whole blocks from the main column to preserve the ends of lines.
        main_blocks = [
            block for block in page.get_text("blocks")
            if block[6] == 0 and block[0] < 440 and block[1] < 700
        ]
        main_blocks.sort(key=lambda block: block[1])
        text = " ".join(" ".join(block[4] for block in main_blocks).split())

        questions = [
            " ".join(rows_by_id[faq_id]["question"].split())
            for faq_id in PAGE_FIVE_IDS
        ]
        positions = [text.index(question) for question in questions]

        if positions != sorted(set(positions)):
            raise ValueError("Page 5 FAQ headings are out of order.")

        for index, faq_id in enumerate(PAGE_FIVE_IDS):
            start = positions[index] + len(questions[index])
            end = positions[index + 1] if index + 1 < len(positions) else len(text)
            answer = text[start:end].strip()

            if not answer:
                raise ValueError(f"No answer extracted for {faq_id}.")

            rows_by_id[faq_id]["answer"] = answer

    def add_pdf_links(self, document, rows_by_id):
        for faq_id, marker in LINK_MARKERS.items():
            row = rows_by_id[faq_id]
            page = document[int(row["source_page"]) - 1]

            urls = {
                link.get("uri", "")
                for link in page.get_links()
                if marker in link.get("uri", "")
            }

            if len(urls) != 1:
                raise ValueError(f"Expected one matching PDF link for {faq_id}.")

            url = urls.pop()
            if row["source_url"] != url:
                row["verified_date"] = ""
            row["source_url"] = url

    def run(self):
        with INPUT_CSV.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            fields = reader.fieldnames
            rows = list(reader)

        rows_by_id = {row["faq_id"]: row for row in rows}

        with fitz.open(REGISTRAR_PDF) as document:
            self.restore_page_five(document, rows_by_id)
            self.add_pdf_links(document, rows_by_id)

        rows_by_id["F25"]["answer"] = rows_by_id["F25"]["answer"].replace(
            "your browner", "your browser"
        )

        OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

        print(f"Saved {len(rows)} FAQs to {OUTPUT_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    FaqReviewer().run()